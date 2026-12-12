"""Regression tests for publishing the generated dataset."""

import json
import os
import re
import shutil
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pyarrow.parquet as pq
import pytest
from omegaconf import OmegaConf


def test_t4scene_rejects_unknown_route_mode(monkeypatch):
    repo = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(repo))
    generator = import_module("scripts.dataset.create_h5_dataset")
    config = OmegaConf.load(repo / "configs/dataset/create_h5_dataset.yaml")
    assert config.route_type == "segment_start"
    config.route_type = "unknown"
    with pytest.raises(ValueError, match="invalid route_type"):
        generator.main.__wrapped__(config)


class Failure:
    """Fail while the bag is being read, after its generator exists."""

    def __init__(self, error):
        self.error = error


@pytest.fixture
def export(tmp_path, monkeypatch):
    """Run the exporter with small synthetic inputs and real H5 and Parquet files."""
    repo = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(repo))
    script = import_module("scripts.dataset.create_h5_dataset")
    config = OmegaConf.load(repo / "configs/dataset/create_h5_dataset.yaml")
    root = tmp_path / "input"
    config.root = str(root)
    config.output_root = str(tmp_path / "shards")
    config.index_root = str(tmp_path / "indexes")
    config.vehicles_json = str(tmp_path / "vehicles.json")
    config.compression = None
    config.jobs = 1
    profile = tmp_path / "window.yaml"
    profile.write_text("mode: window\n")
    config.generation_profile = str(profile)
    Path(config.vehicles_json).write_text(
        json.dumps(
            {
                "car": {
                    "ego_wheel_base": 2.8,
                    "ego_front_overhang": 0.8,
                    "ego_length": 4.8,
                    "ego_width": 2.0,
                }
            }
        )
    )
    map_path = root / "area" / "map" / "v1" / "lanelet2_map.osm"
    map_path.parent.mkdir(parents=True)
    map_path.write_text("original map")
    bags = []
    for i in range(2):
        bag = root / "area" / "train" / "day" / str(i)
        bag.mkdir(parents=True)
        (bag / "metadata.yaml").write_text("metadata")
        (bag / "input.mcap").write_text("recording")
        (bag / "log_file_info.json").write_text(
            json.dumps(
                {"project_id": "car", "area_map_id": "map", "area_map_version_id": "v1"}
            )
        )
        bags.append(bag)

    shutdowns = []

    class InlinePool:
        def __init__(self, **_):
            pass

        def shutdown(self, **kwargs):
            shutdowns.append(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def map(self, fn, jobs, *, chunksize):
            assert chunksize == 1
            return map(fn, jobs)

    results = {str(bags[0]): 101, str(bags[1]): 102}
    generated = []

    def fake_generator(entry, vehicle, config):
        generated.append(entry.bag_path)
        frame = results[entry.bag_path]
        if isinstance(frame, BaseException):
            raise frame
        generator = SimpleNamespace(
            num_candidates=1,
            pose_frame_id="map",
            traffic_light_timeout_s=0.2,
            done=False,
            all_frames=1,
            usable_frames=1,
            failed_frames=0,
            skipped=False,
            warnings=[],
        )

        def next_chunk(_):
            generator.done = True
            if isinstance(frame, Failure):
                raise frame.error
            if frame is None:
                return {"frames": {}, "metadata": {"frame_time_ns": np.array([])}}
            metadata = {
                key: np.zeros(1)
                for key in (
                    "x",
                    "y",
                    "z",
                    "qx",
                    "qy",
                    "qz",
                    "ego_speed_mps",
                    "ego_yaw_rate_rps",
                    "turn_indicator",
                    "num_objects",
                )
            }
            metadata["qw"] = np.ones(1)
            metadata["frame_time_ns"] = np.array([frame])
            return {
                "frames": {"value": np.ones((1, 1), dtype=np.float32)},
                "metadata": metadata,
            }

        generator.next_chunk = next_chunk
        return generator

    monkeypatch.setattr(script, "generation_fingerprint", lambda *_: "test producer")
    monkeypatch.setattr(script, "vehicle_box_offsets", lambda _: ({}, {}))
    monkeypatch.setattr(script, "ProcessPoolExecutor", InlinePool)
    monkeypatch.setattr(script, "build_t4scene_generator", fake_generator)
    indexes = Path(config.index_root)

    def rows():
        table = pq.read_table(indexes / "train.parquet")
        paths = [indexes / value for value in table["h5_path"].to_pylist()]
        times = table["frame_time_ns"].to_pylist()
        for path, time_ns in zip(paths, times, strict=True):
            with h5py.File(path, "r") as shard:
                assert time_ns == shard["metadata"]["frame_time_ns"][0]
        return paths, times

    return SimpleNamespace(
        run=lambda: script.main.__wrapped__(config),
        config=config,
        bags=bags,
        map_path=map_path,
        indexes=indexes,
        results=results,
        generated=generated,
        rows=rows,
        shutdowns=shutdowns,
        root=root,
        output_root=Path(config.output_root),
    )


def test_long_bag_runs_before_shorter_bag_on_the_same_map(export):
    for bag, seconds in zip(export.bags, (10, 1000), strict=True):
        (bag / "metadata.yaml").write_text(
            "rosbag2_bagfile_information:\n"
            f"  duration: {{nanoseconds: {seconds * 1_000_000_000}}}\n"
        )

    export.run()

    assert export.generated == [str(export.bags[1]), str(export.bags[0])]
    assert export.rows()[1] == [102, 101]


def test_export_uses_one_profile_even_if_the_source_changes(export, monkeypatch):
    script = import_module("scripts.dataset.create_h5_dataset")
    build = script.build_t4scene_generator
    source = Path(export.config.generation_profile)
    original = source.read_bytes()
    observed = []

    def edit_during_export(entry, vehicle, config):
        observed.append(Path(config.generation_profile).read_bytes())
        source.write_text("mode: range\n")
        return build(entry, vehicle, config)

    monkeypatch.setattr(script, "build_t4scene_generator", edit_during_export)
    export.run()
    assert observed == [original, original]


def test_overwrite_omits_failed_bag_without_retiring_old_shards(export):
    export.run()
    old_paths, _ = export.rows()
    with h5py.File(old_paths[1], "a") as shard:
        del shard.attrs["producer"]
    # Missing metadata is a recording-specific failure even if an old shard exists.
    (export.bags[1] / "metadata.yaml").unlink()
    export.results[str(export.bags[0])] = 201
    export.config.overwrite = True
    export.run()
    new_paths, times = export.rows()
    assert times == [201]
    assert not set(new_paths) & set(old_paths)
    assert all(path.is_file() for path in old_paths)
    assert json.loads((export.indexes / "train.failed-bags.json").read_text()) == [
        {"bag_path": "area/train/day/1", "reason": "rosbag metadata.yaml is missing"},
    ]


def test_interrupted_overwrite_preserves_index_and_resumes(export):
    export.run()
    old_paths, _ = export.rows()
    export.config.overwrite = True
    export.results[str(export.bags[0])] = 201
    export.results[str(export.bags[1])] = RuntimeError("worker stopped")
    with pytest.raises(RuntimeError, match="worker stopped"):
        export.run()
    assert export.rows() == (old_paths, [101, 102])

    export.config.overwrite = False
    export.results[str(export.bags[1])] = 202
    profile = Path(export.config.generation_profile)
    moved = profile.with_name("relocated.yaml")
    moved.write_text("mode: range\n")
    export.config.generation_profile = str(moved)
    with pytest.raises(ValueError, match="cannot resume a different export"):
        export.run()
    moved.write_bytes(profile.read_bytes())
    export.generated.clear()
    export.run()
    new_paths, times = export.rows()
    assert times == [201, 202]
    assert not set(new_paths) & set(old_paths)
    assert export.generated == [str(export.bags[1])]
    assert not list(export.indexes.glob(".h5-export-*.in-progress.json"))


@pytest.mark.parametrize("changed", ["map", "projector", "bag"])
def test_resume_regenerates_a_shard_whose_input_changed(export, changed):
    export.results[str(export.bags[1])] = RuntimeError("worker stopped")
    with pytest.raises(RuntimeError, match="worker stopped"):
        export.run()
    paths = {
        "map": export.map_path,
        "projector": export.map_path.with_name("map_projector_info.yaml"),
        "bag": export.bags[0] / "input.mcap",
    }
    paths[changed].write_text("changed input")
    export.results[str(export.bags[1])] = 102
    export.generated.clear()
    export.run()
    # The finished shard is generated again instead of stopping the export.
    assert str(export.bags[0]) in export.generated
    assert export.rows()[1] == [101, 102]
    log = next(export.indexes.glob("*.log"))
    assert re.fullmatch(r"\d{4}(-\d{2}){5}-\d+\.log", log.name)
    assert "input files changed" in log.read_text()


def test_resume_ignores_inode_and_change_time(export):
    export.results[str(export.bags[1])] = RuntimeError("worker stopped")
    with pytest.raises(RuntimeError, match="worker stopped"):
        export.run()
    # chmod rewrites the change time and a replacement file gets a new inode.
    mcap = export.bags[0] / "input.mcap"
    stat = mcap.stat()
    os.chmod(mcap, 0o600)
    replacement = mcap.with_name("replacement")
    replacement.write_bytes(mcap.read_bytes())
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    replacement.replace(mcap)
    export.results[str(export.bags[1])] = 102
    export.generated.clear()
    export.run()
    assert export.generated == [str(export.bags[1])]


def test_source_fingerprint_survives_moving_the_input_root(export, tmp_path):
    script = import_module("scripts.dataset.create_h5_dataset")
    entry = script.discover_bags(export.root, ["train"])[0]
    fingerprint = entry.source_fingerprint()
    moved = tmp_path / "moved"
    shutil.copytree(export.root, moved)
    relocated = script.discover_bags(moved, ["train"])[0]
    assert relocated.source_fingerprint() == fingerprint


def test_shutdown_joins_workers_after_executor_clears_its_processes():
    script = import_module("scripts.dataset.create_h5_dataset")
    calls = []

    class Process:
        def terminate(self):
            calls.append("terminate")

        def join(self):
            calls.append("join")

    class Executor:
        _processes = {1: Process()}

        def shutdown(self, *, wait, cancel_futures):
            assert not wait and cancel_futures
            self._processes = None
            calls.append("shutdown")

    script.shutdown_now(Executor())
    assert calls == ["shutdown", "terminate", "join"]


def test_unreadable_recording_is_skipped_and_reported(export):
    error = RuntimeError("sqlite3 database is corrupt")
    export.results[str(export.bags[1])] = Failure(error)
    export.run()
    assert export.rows()[1] == [101]
    failures = json.loads((export.indexes / "train.failed-bags.json").read_text())
    assert failures == [
        {
            "bag_path": "area/train/day/1",
            "reason": "cannot read frames: RuntimeError: sqlite3 database is corrupt",
        }
    ]
    assert not list(export.output_root.rglob("*.incomplete"))


def test_inconsistent_frame_times_fail_only_their_bag(export, monkeypatch):
    script = import_module("scripts.dataset.create_h5_dataset")
    original = script.validate_chunk

    def reject_second_bag(chunk, expected_keys, last_time_ns):
        if int(chunk["metadata"]["frame_time_ns"][0]) == 102:
            raise ValueError("native result contains non-increasing frame times")
        return original(chunk, expected_keys, last_time_ns)

    monkeypatch.setattr(script, "validate_chunk", reject_second_bag)
    export.run()
    assert export.rows()[1] == [101]
    (failure,) = json.loads((export.indexes / "train.failed-bags.json").read_text())
    assert "non-increasing frame times" in failure["reason"]


def test_fatal_worker_error_stops_the_pool_and_keeps_known_failures(export):
    (export.bags[0] / "metadata.yaml").unlink()
    export.results[str(export.bags[1])] = MemoryError("worker killed")
    with pytest.raises(MemoryError):
        export.run()
    assert export.shutdowns == [{"wait": False, "cancel_futures": True}]
    # The aborted run does not replace a complete report.
    assert not (export.indexes / "train.failed-bags.json").exists()
    partial = json.loads(
        (export.indexes / "train.failed-bags.partial.json").read_text()
    )
    assert [item["bag_path"] for item in partial] == ["area/train/day/0"]


def test_split_without_frames_closes_the_export(export):
    valid = export.root / "area" / "valid" / "day" / "0"
    valid.mkdir(parents=True)
    (valid / "metadata.yaml").write_text("metadata")
    (valid / "log_file_info.json").write_text(
        json.dumps(
            {"project_id": "car", "area_map_id": "map", "area_map_version_id": "v1"}
        )
    )
    export.results[str(valid)] = None
    export.config.splits = ["train", "valid"]
    with pytest.raises(RuntimeError, match="no bag produced valid frames in valid"):
        export.run()
    assert export.rows()[1] == [101, 102]
    assert not list(export.indexes.glob(".h5-export-*.in-progress.json"))
    # The failed split can be run on its own.
    export.config.splits = ["valid"]
    export.results[str(valid)] = 103
    export.run()
    assert (export.indexes / "valid.parquet").is_file()


def test_compression_must_be_readable_by_the_dataloader(export):
    export.config.compression = "gzip"
    with pytest.raises(ValueError, match="compression must be zstd or null"):
        export.run()


def test_resume_identity_tracks_profile_contents_not_location(tmp_path, monkeypatch):
    from dataclasses import replace

    repo = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(repo))
    script = import_module("scripts.dataset.create_h5_dataset")
    monkeypatch.setattr(script, "producer_fingerprint", lambda: b"fixed-build")
    profile = tmp_path / "window.yaml"
    moved = tmp_path / "moved.yaml"
    profile.write_text("resampling: {traffic_lights: {max_age_ns: 200000000}}\n")
    moved.write_bytes(profile.read_bytes())
    config = script.WorkerConfig(
        output_root="output",
        index_root="indexes",
        frame_interval_s=0.1,
        min_travel_distance=0,
        topic_drop_thresholds={},
        generation_profile=str(profile),
        neighbor_observation_timeout_s=0.3,
        route_type="segment_start",
        agent_width_offsets={"car": 0.0},
        agent_front_extensions={"car": 0.0},
        compression="zstd",
        resume=True,
    )
    vehicle = script.VehicleParameters(3.7, 4.5, 2.0, 2.8)
    original = script.generation_fingerprint(config, vehicle)
    relocated = replace(config, generation_profile=str(moved))
    assert script.generation_fingerprint(relocated, vehicle) == original
    moved.write_text("resampling: {traffic_lights: {max_age_ns: 300000000}}\n")
    assert script.generation_fingerprint(relocated, vehicle) != original
