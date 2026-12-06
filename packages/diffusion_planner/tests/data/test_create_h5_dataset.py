"""Regression tests for publishing the generated dataset."""

import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pyarrow.parquet as pq
import pytest
from omegaconf import OmegaConf


def test_t4scene_requires_ego_start(monkeypatch):
    repo = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(repo))
    generator = import_module("scripts.dataset.create_h5_dataset")
    config = OmegaConf.load(repo / "configs/dataset/create_h5_dataset.yaml")
    assert config.backend == "legacy"
    assert config.route_type == "segment_start"
    config.backend = "t4scene"
    with pytest.raises(
        ValueError, match="backend=t4scene requires route_type=ego_start"
    ):
        generator.main.__wrapped__(config)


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
    config.backend = "t4scene"
    config.route_type = "ego_start"
    config.compression = None
    config.jobs = 1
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

    class InlinePool:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def map(self, fn, jobs, *, chunksize):
            return map(fn, jobs)

    results = {str(bags[0]): 101, str(bags[1]): 102}
    generated = []

    def fake_generator(entry, vehicle, config):
        generated.append(entry.bag_path)
        frame = results[entry.bag_path]
        if isinstance(frame, Exception):
            raise frame
        generator = SimpleNamespace(
            num_candidates=1,
            pose_frame_id="map",
            done=False,
            all_frames=1,
            usable_frames=1,
            failed_frames=0,
            skipped=False,
            warnings=[],
        )

        def next_chunk(_):
            generator.done = True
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
    )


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
    export.generated.clear()
    export.run()
    new_paths, times = export.rows()
    assert times == [201, 202]
    assert not set(new_paths) & set(old_paths)
    assert export.generated == [str(export.bags[1])]
    assert not list(export.indexes.glob(".h5-export-*.in-progress.json"))


@pytest.mark.parametrize("changed", ["map", "projector", "bag"])
def test_resume_rejects_a_changed_input(export, changed):
    export.results[str(export.bags[1])] = RuntimeError("worker stopped")
    with pytest.raises(RuntimeError, match="worker stopped"):
        export.run()
    paths = {
        "map": export.map_path,
        "projector": export.map_path.with_name("map_projector_info.yaml"),
        "bag": export.bags[0] / "input.mcap",
    }
    paths[changed].write_text("changed input")
    with pytest.raises(ValueError, match="source_sha256"):
        export.run()
