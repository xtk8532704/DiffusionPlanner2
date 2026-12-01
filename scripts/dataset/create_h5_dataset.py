"""Build one preprocessed H5 file per rosbag and one Parquet index per split."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib import import_module
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin
import hydra
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import DictConfig
from tqdm import tqdm

from diffusion_planner.data.h5_layout import (
    PACKED_DATASET,
    PackedLayout,
    create_packed_dataset,
    packed_layout,
)
from diffusion_planner.data.scene_h5 import (
    BagFrameGenerator,
    RosbagFrameReader,
    VehicleParameters,
    validate_timeouts,
    vehicle_box_offsets,
)
from diffusion_planner.version import DATASET_FORMAT_NAME, DATASET_FORMAT_VERSION

# sft_train / sft_valid hold the bags labeled dp:sft_training / dp:sft_validation: a
# site-specific way of driving that only the SFT for that site may learn, not the pretraining.
SPLITS = ("train", "valid", "auto", "sft_train", "sft_valid")
# Candidates generated and written per step. One frame holds about 1.5 MB of tensors, so a
# chunk stays well below glibc's mmap threshold (32 MB) and its memory is reused.
CHUNK_CANDIDATES = 16
# Change when the producer changes frame selection or the values it writes.
SHARD_PRODUCER = "t4scene-diffusion-planner-v2"


hdf5plugin.register(filters="zstd")


@dataclass(frozen=True)
class BagEntry:
    """One source bag and the metadata needed to generate its output."""

    bag_path: str
    relative_bag_path: str
    map_path: str
    project_id: str
    area_map_id: str
    area_map_version_id: str
    split: str

    def source_attributes(self) -> dict[str, str]:
        return {
            "source_bag_path": self.relative_bag_path,
            "project_id": self.project_id,
            "area_map_id": self.area_map_id,
            "area_map_version_id": self.area_map_version_id,
            "split": self.split,
        }


@dataclass(frozen=True)
class WorkerConfig:
    """Primitive generation settings safe to send to worker processes."""

    output_root: str
    index_root: str
    frame_interval_s: float
    min_travel_distance: float
    topic_drop_thresholds: dict[str, float]
    traffic_light_timeout_s: float
    neighbor_observation_timeout_s: float
    agent_width_offsets: dict[str, float]
    agent_front_extensions: dict[str, float]
    compression: str | None
    overwrite: bool
    resume: bool


@dataclass(frozen=True)
class BagResult:
    """Small result returned from a worker after its H5 file is complete."""

    table: pa.Table | None
    warnings: list[str]
    all_frames: int
    usable_frames: int
    created_frames: int
    failed_frames: int
    skipped: bool
    resumed: bool


def load_vehicles_json(path: str) -> dict[str, VehicleParameters]:
    """Read the ego dimensions of each project id from a json.

    The file states them the way a rosbag-to-npz converter does, measuring from the rear
    axle, so ``base_link_to_front`` is ``ego_wheel_base + ego_front_overhang``. A project
    whose entry lacks one of the four keys is left out: it only matters if a bag of that
    project is scanned, and the caller already reports those.
    """
    entries = json.loads(Path(path).expanduser().read_text())
    needed = ("ego_wheel_base", "ego_front_overhang", "ego_length", "ego_width")
    return {
        str(project): VehicleParameters(
            base_link_to_front=float(values["ego_wheel_base"])
            + float(values["ego_front_overhang"]),
            vehicle_length=float(values["ego_length"]),
            vehicle_width=float(values["ego_width"]),
            wheel_base=float(values["ego_wheel_base"]),
        )
        for project, values in entries.items()
        if all(key in values for key in needed)
    }


def discover_bags(root: Path, splits: Sequence[str]) -> list[BagEntry]:
    """Discover the bags of the requested splits, preserving their hierarchy relative to root.

    A bag's split is the name of its grandparent directory
    (``<area>/<split>/<date>/<time>``); bags outside the requested splits are ignored.
    """
    entries = []
    for info_path in sorted(root.rglob("log_file_info.json")):
        bag_path = info_path.parent
        split = bag_path.parents[1].name
        if not (bag_path / "metadata.yaml").is_file() or split not in splits:
            continue
        info = json.loads(info_path.read_text(encoding="utf-8"))
        map_version = str(info["area_map_version_id"])
        map_path = bag_path.parents[2] / "map" / map_version / "lanelet2_map.osm"
        if not map_path.is_file():
            raise FileNotFoundError(f"map not found for {bag_path}: {map_path}")
        relative = bag_path.relative_to(root)
        if relative == Path("."):
            relative = Path(bag_path.name)
        entries.append(
            BagEntry(
                bag_path=str(bag_path),
                relative_bag_path=relative.as_posix(),
                map_path=str(map_path),
                project_id=str(info["project_id"]),
                area_map_id=str(info["area_map_id"]),
                area_map_version_id=map_version,
                split=split,
            )
        )
    return entries


def h5_relative_path(entry: BagEntry) -> Path:
    """Return the portable H5 path stored in the Parquet index."""
    return Path(entry.relative_bag_path) / "frames.h5"


def validate_chunk(
    chunk: Mapping[str, Any], expected_keys: set[str] | None, last_time_ns: int | None
) -> int:
    """Validate one generated chunk before it is written and return its frame count."""
    frames = chunk["frames"]
    frame_times = np.asarray(chunk["metadata"]["frame_time_ns"])
    num_frames = len(frame_times)
    if num_frames == 0:
        return 0
    if not frames:
        raise ValueError("native result contains metadata but no frame tensors")
    if expected_keys is not None and set(frames) != expected_keys:
        raise ValueError("native result changed its tensor keys between chunks")
    times = frame_times if last_time_ns is None else np.r_[last_time_ns, frame_times]
    if len(times) > 1 and not np.all(times[1:] > times[:-1]):
        raise ValueError("native result contains non-increasing frame times")
    for group_name, arrays in (("frames", frames), ("metadata", chunk["metadata"])):
        for key, values in arrays.items():
            array = np.asarray(values)
            if array.ndim == 0 or len(array) != num_frames:
                raise ValueError(
                    f"{group_name}/{key} has first dimension {array.shape}, expected {num_frames}"
                )
            if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
                raise ValueError(f"{group_name}/{key} contains NaN or infinity")
    return num_frames


def generation_fingerprint(config: WorkerConfig, vehicle: VehicleParameters) -> str:
    """Identify settings that affect the shard, independent of where it is written."""
    settings = asdict(config)
    for key in ("output_root", "index_root", "overwrite", "resume"):
        settings.pop(key)
    if any(config.agent_width_offsets.values()) or any(
        config.agent_front_extensions.values()
    ):
        # Native expansion applies only to boxes and requires a usable heading to extend the front.
        settings["box_expansion_policy"] = "t4scene-tracked-boxes-v1"
    payload = json.dumps(
        {"settings": settings, "vehicle": asdict(vehicle)}, sort_keys=True
    ).encode()
    profile = import_module("diffusion_planner_adapter").window_profile().read_bytes()
    digest = hashlib.sha256(profile)
    digest.update(payload)
    return digest.hexdigest()


def _open_h5(
    path: Path,
    entry: BagEntry,
    generator: Any,
    frames: Mapping[str, Any],
    config: WorkerConfig,
    generation_id: str,
) -> tuple[h5py.File, h5py.Dataset, PackedLayout]:
    """Create the H5 file and its packed frame dataset sized for every candidate frame."""
    file = h5py.File(path, "w")
    file.attrs["format"] = DATASET_FORMAT_NAME
    file.attrs["format_version"] = DATASET_FORMAT_VERSION
    file.attrs["producer"] = SHARD_PRODUCER
    file.attrs["generation_config_sha256"] = generation_id
    file.attrs.update(entry.source_attributes())
    file.attrs["source_map_path"] = entry.map_path
    file.attrs["pose_frame_id"] = generator.pose_frame_id
    file.attrs["frame_interval_s"] = config.frame_interval_s
    file.attrs["traffic_light_timeout_s"] = config.traffic_light_timeout_s
    file.attrs["neighbor_observation_timeout_s"] = config.neighbor_observation_timeout_s
    file.attrs["agent_width_offsets"] = json.dumps(config.agent_width_offsets)
    file.attrs["agent_front_extensions"] = json.dumps(config.agent_front_extensions)
    compression = (
        dict(hdf5plugin.Zstd())
        if config.compression == "zstd"
        else {"compression": config.compression}
    )
    # Every tensor of a frame goes in one row (one chunk), read at once. Unwritten
    # chunks take no space, and the dataset is trimmed at the end.
    layout = PackedLayout.from_arrays(frames)
    dataset = create_packed_dataset(
        file,
        layout,
        generator.num_candidates,
        compression,
        shuffle=config.compression is not None,
    )
    return file, dataset, layout


def write_h5(
    path: Path,
    entry: BagEntry,
    generator: Any,
    config: WorkerConfig,
    generation_id: str,
) -> dict[str, np.ndarray] | None:
    """Generate the frames of one bag chunk by chunk, write them, and atomically publish
    the H5 file. Return the frame metadata, or None when no frame was created (and no
    file is written)."""
    temporary = path.with_suffix(path.suffix + ".incomplete")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary.unlink(missing_ok=True)
    file = None
    try:
        dataset: h5py.Dataset | None = None
        layout: PackedLayout | None = None
        metadata_parts: list[Mapping[str, Any]] = []
        num_frames = 0
        last_time_ns = None
        while not generator.done:
            chunk = generator.next_chunk(CHUNK_CANDIDATES)
            expected_keys = set(layout.keys) if layout is not None else None
            count = validate_chunk(chunk, expected_keys, last_time_ns)
            if count == 0:
                continue
            if file is None:
                file, dataset, layout = _open_h5(
                    temporary, entry, generator, chunk["frames"], config, generation_id
                )
            assert dataset is not None and layout is not None
            dataset[num_frames : num_frames + count] = layout.pack(chunk["frames"])
            num_frames += count
            last_time_ns = int(chunk["metadata"]["frame_time_ns"][-1])
            metadata_parts.append(chunk["metadata"])
        if file is None or dataset is None:
            return None

        dataset.resize(num_frames, axis=0)
        metadata = {
            key: np.concatenate([part[key] for part in metadata_parts])
            for key in metadata_parts[0]
        }
        metadata_group = file.create_group("metadata")
        for key, values in metadata.items():
            metadata_group.create_dataset(key, data=values)
        file.attrs["num_frames"] = num_frames
        file.close()
        file = None
        temporary.replace(path)
        return metadata
    except BaseException:
        if file is not None:
            file.close()
        temporary.unlink(missing_ok=True)
        raise


def read_existing_h5(path: Path, generation_id: str, entry: BagEntry) -> dict[str, Any]:
    """Validate an existing shard and load the metadata needed to rebuild its index."""
    with h5py.File(path, "r") as file:
        if file.attrs.get("format") != DATASET_FORMAT_NAME:
            raise ValueError(f"unexpected H5 format: {path}")
        format_version = file.attrs.get("format_version")
        if not isinstance(format_version, (int, np.integer)):
            raise ValueError(f"invalid H5 format version: {path}")
        if int(format_version) != DATASET_FORMAT_VERSION:
            raise ValueError(
                f"unsupported H5 format version: {path}; regenerate with overwrite=true"
            )
        if (
            file.attrs.get("producer") != SHARD_PRODUCER
            or file.attrs.get("generation_config_sha256") != generation_id
        ):
            raise ValueError(
                f"cannot resume {path}: shard uses a different generator or configuration. "
                "Use a separate output_root or regenerate with overwrite=true"
            )
        for key, expected in entry.source_attributes().items():
            stored = file.attrs.get(key)
            if stored != expected:
                raise ValueError(
                    f"cannot resume {path}: stored {key} is {stored!r}, expected {expected!r}. "
                    "Use a separate output_root or regenerate with overwrite=true"
                )
        if "metadata" not in file:
            raise ValueError(f"missing metadata group: {path}")

        num_frames_value = file.attrs.get("num_frames")
        if not isinstance(num_frames_value, (int, np.integer)):
            raise ValueError(f"invalid or missing H5 num_frames: {path}")
        num_frames = int(num_frames_value)

        metadata_object = file["metadata"]
        if not isinstance(metadata_object, h5py.Group):
            raise ValueError(f"H5 metadata must be a group: {path}")
        # Shards written before the packed layout are reused as they are.
        if packed_layout(file) is not None:
            frame_datasets = {PACKED_DATASET: file[PACKED_DATASET]}
        elif isinstance(file.get("frames"), h5py.Group):
            frame_datasets = dict(file["frames"].items())
        else:
            raise ValueError(f"missing frame tensors: {path}")

        frame_lengths: set[int] = set()
        for key, values in frame_datasets.items():
            if not isinstance(values, h5py.Dataset):
                raise ValueError(f"H5 {key} must be a dataset: {path}")
            if values.chunks is None or values.chunks[0] != 1:
                raise ValueError(
                    f"H5 {key} is not chunked per frame: {path}; "
                    "regenerate with overwrite=true"
                )
            frame_lengths.add(len(values))

        metadata: dict[str, np.ndarray] = {}
        metadata_lengths: set[int] = set()
        for key, values in metadata_object.items():
            if not isinstance(values, h5py.Dataset):
                raise ValueError(f"H5 metadata/{key} must be a dataset: {path}")
            metadata[key] = np.asarray(values[...])
            metadata_lengths.add(len(values))
        if frame_lengths != {num_frames} or metadata_lengths != {num_frames}:
            raise ValueError(f"inconsistent first dimensions in {path}")
        pose_frame_id = file.attrs.get("pose_frame_id", "")
        if isinstance(pose_frame_id, bytes):
            pose_frame_id = pose_frame_id.decode("utf-8")
        if not isinstance(pose_frame_id, str):
            raise ValueError(f"invalid H5 pose_frame_id: {path}")
        return {"metadata": metadata, "pose_frame_id": pose_frame_id}


def make_index_table(
    entry: BagEntry,
    h5_path: Path,
    index_root: Path,
    metadata: Mapping[str, np.ndarray],
    pose_frame_id: str,
) -> pa.Table:
    """Build the Parquet rows corresponding exactly to one H5 shard."""
    stored_h5_path = Path(os.path.relpath(h5_path, start=index_root)).as_posix()
    num_frames = len(metadata["frame_time_ns"])
    return pa.table(
        {
            "h5_path": pa.array([stored_h5_path] * num_frames, pa.string()),
            "frame_index": pa.array(np.arange(num_frames, dtype=np.int64)),
            "frame_time_ns": pa.array(metadata["frame_time_ns"], pa.int64()),
            "x": pa.array(metadata["x"], pa.float64()),
            "y": pa.array(metadata["y"], pa.float64()),
            "z": pa.array(metadata["z"], pa.float64()),
            "qx": pa.array(metadata["qx"], pa.float64()),
            "qy": pa.array(metadata["qy"], pa.float64()),
            "qz": pa.array(metadata["qz"], pa.float64()),
            "qw": pa.array(metadata["qw"], pa.float64()),
            "pose_frame_id": pa.array([pose_frame_id] * num_frames, pa.string()),
            "ego_speed_mps": pa.array(metadata["ego_speed_mps"], pa.float32()),
            "ego_yaw_rate_rps": pa.array(metadata["ego_yaw_rate_rps"], pa.float32()),
            "turn_indicator": pa.array(metadata["turn_indicator"], pa.uint8()),
            "num_objects": pa.array(metadata["num_objects"], pa.int32()),
            "project_id": pa.array([entry.project_id] * num_frames, pa.string()),
            "area_map_id": pa.array([entry.area_map_id] * num_frames, pa.string()),
            "area_map_version_id": pa.array(
                [entry.area_map_version_id] * num_frames, pa.string()
            ),
            "split": pa.array([entry.split] * num_frames, pa.string()),
        }
    )


def process_bag(
    packed: tuple[BagEntry, VehicleParameters, WorkerConfig],
) -> BagResult:
    """Generate or resume one H5 shard and return its index rows."""
    entry, vehicle, config = packed
    relative_h5 = h5_relative_path(entry)
    output_path = Path(config.output_root) / relative_h5
    index_root = Path(config.index_root)
    generation_id = generation_fingerprint(config, vehicle)
    if output_path.exists():
        if config.overwrite:
            pass
        elif config.resume:
            existing = read_existing_h5(output_path, generation_id, entry)
            table = make_index_table(
                entry,
                output_path,
                index_root,
                existing["metadata"],
                existing["pose_frame_id"],
            )
            return BagResult(table, [], 0, 0, table.num_rows, 0, False, True)
        else:
            raise FileExistsError(f"H5 output already exists: {output_path}")

    reader = RosbagFrameReader(
        entry.bag_path,
        entry.map_path,
        vehicle,
        frame_interval_s=config.frame_interval_s,
        traffic_light_timeout_s=config.traffic_light_timeout_s,
        neighbor_observation_timeout_s=config.neighbor_observation_timeout_s,
        agent_width_offsets=config.agent_width_offsets,
        agent_front_extensions=config.agent_front_extensions,
    )
    generator = BagFrameGenerator(
        reader,
        min_travel_distance=config.min_travel_distance,
        topic_drop_thresholds=config.topic_drop_thresholds,
    )
    metadata = write_h5(output_path, entry, generator, config, generation_id)
    created_frames = 0 if metadata is None else len(metadata["frame_time_ns"])
    table = (
        None
        if metadata is None
        else make_index_table(
            entry, output_path, index_root, metadata, generator.pose_frame_id
        )
    )
    return BagResult(
        table,
        list(generator.warnings),
        generator.all_frames,
        generator.usable_frames,
        created_frames,
        generator.failed_frames,
        generator.skipped,
        False,
    )


@hydra.main(
    version_base=None,
    config_path="../../configs",
    config_name="dataset/create_h5_dataset",
)
def main(config: DictConfig) -> None:
    """Build H5 shards and one Parquet index per split."""
    requested_splits = [str(split) for split in config.splits]
    invalid = sorted(set(requested_splits) - set(SPLITS))
    if not requested_splits or invalid:
        raise ValueError(
            f"splits must be a non-empty subset of {', '.join(SPLITS)}: {requested_splits}"
        )
    requested_splits = [split for split in SPLITS if split in requested_splits]
    if config.jobs < 1:
        raise ValueError(f"jobs must be at least 1: {config.jobs}")
    validate_timeouts(
        float(config.traffic_light_timeout_s),
        float(config.neighbor_observation_timeout_s),
    )

    root = Path(config.root).expanduser().resolve()
    output_root = Path(config.output_root).expanduser().resolve()
    index_root = Path(config.index_root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")

    entries = discover_bags(root, requested_splits)
    if config.limit is not None:
        limit = int(config.limit)
        entries = [
            entry
            for split in requested_splits
            for entry in [item for item in entries if item.split == split][:limit]
        ]
    if not entries:
        raise FileNotFoundError(
            f"no rosbags of {', '.join(requested_splits)} found under {root}"
        )

    splits = [
        split for split in requested_splits if any(e.split == split for e in entries)
    ]
    index_paths = {split: index_root / f"{split}.parquet" for split in splits}
    for index_path in index_paths.values():
        if index_path.exists() and not config.overwrite:
            raise FileExistsError(f"Parquet index already exists: {index_path}")

    vehicles = load_vehicles_json(str(config.vehicles_json))
    unknown = sorted({entry.project_id for entry in entries} - set(vehicles))
    if unknown:
        raise ValueError(f"no vehicle configured for project(s): {', '.join(unknown)}")

    intervals = config.frame_interval
    if not isinstance(config.big_bounding_box, bool):
        raise ValueError(
            f"big_bounding_box must be true or false: {config.big_bounding_box!r}"
        )
    width_offsets, front_extensions = vehicle_box_offsets(config.big_bounding_box)
    worker_configs = {
        split: WorkerConfig(
            output_root=str(output_root),
            index_root=str(index_root),
            frame_interval_s=float(intervals.get(split, intervals.default)),
            min_travel_distance=float(config.min_travel_distance),
            topic_drop_thresholds={
                str(topic): float(limit)
                for topic, limit in config.topic_drop_thresholds.items()
            },
            traffic_light_timeout_s=float(config.traffic_light_timeout_s),
            neighbor_observation_timeout_s=float(config.neighbor_observation_timeout_s),
            agent_width_offsets=width_offsets,
            agent_front_extensions=front_extensions,
            compression=None if config.compression is None else str(config.compression),
            overwrite=bool(config.overwrite),
            resume=bool(config.resume),
        )
        for split in splits
    }
    packed = [
        (entry, vehicles[entry.project_id], worker_configs[entry.split])
        for entry in entries
    ]

    output_root.mkdir(parents=True, exist_ok=True)
    index_root.mkdir(parents=True, exist_ok=True)
    temporary_indexes = {
        split: path.with_suffix(path.suffix + ".incomplete")
        for split, path in index_paths.items()
    }
    for temporary_index in temporary_indexes.values():
        temporary_index.unlink(missing_ok=True)
    warning_log_path = index_root / datetime.now().strftime("%Y-%m-%d-%H-%M-%S.log")
    writers: dict[str, pq.ParquetWriter] = {}
    empty_shards: list[Path] = []
    split_frames = dict.fromkeys(splits, 0)
    split_bags = {split: sum(e.split == split for e in entries) for split in splits}
    total_frames = failed_frames = skipped_bags = empty_bags = resumed_bags = 0
    try:
        with (
            warning_log_path.open("w", encoding="utf-8") as warning_log,
            ProcessPoolExecutor(max_workers=int(config.jobs)) as executor,
        ):
            progress = tqdm(
                zip(entries, executor.map(process_bag, packed), strict=True),
                total=len(entries),
                unit="bag",
                smoothing=0.0,
            )
            for entry, result in progress:
                for warning in result.warnings:
                    warning_log.write(f"{entry.bag_path}: {warning}\n")
                warning_log.flush()
                failed_frames += result.failed_frames
                skipped_bags += int(result.skipped)
                resumed_bags += int(result.resumed)
                if result.table is None or result.table.num_rows == 0:
                    empty_bags += int(not result.skipped)
                    if config.overwrite:
                        empty_shards.append(output_root / h5_relative_path(entry))
                    continue
                writer = writers.get(entry.split)
                if writer is None:
                    writer = pq.ParquetWriter(
                        temporary_indexes[entry.split], result.table.schema
                    )
                    writers[entry.split] = writer
                writer.write_table(result.table)
                split_frames[entry.split] += result.table.num_rows
                total_frames += result.table.num_rows
                progress.set_postfix(frames=total_frames, resumed=resumed_bags)
        if not writers and not config.overwrite:
            raise RuntimeError("no bag produced any valid frame")
        written_splits = [split for split in splits if split in writers]
        for writer in writers.values():
            writer.close()
        writers.clear()
        for split in splits:
            if split in written_splits:
                temporary_indexes[split].replace(index_paths[split])
            elif config.overwrite:
                index_paths[split].unlink(missing_ok=True)
        # Retire empty shards only after the published indexes no longer reference them.
        for path in empty_shards:
            path.unlink(missing_ok=True)
    except BaseException:
        for writer in writers.values():
            writer.close()
        for temporary_index in temporary_indexes.values():
            temporary_index.unlink(missing_ok=True)
        raise

    for split in splits:
        if split in written_splits:
            print(
                f"wrote {index_paths[split]}: {split_frames[split]} frames "
                f"from {split_bags[split]} bag(s)"
            )
        else:
            print(
                f"no valid frame in {split}: {split_bags[split]} bag(s), index not written"
            )
    print(
        f"{total_frames} frames from {len(entries)} bag(s), "
        f"{resumed_bags} resumed, {skipped_bags} skipped, {empty_bags} empty, "
        f"{failed_frames} frame generation failure(s)"
    )
    print(f"H5 root: {output_root}")
    if warning_log_path.stat().st_size:
        print(f"wrote warnings to {warning_log_path}")
    else:
        warning_log_path.unlink()


if __name__ == "__main__":
    main()
