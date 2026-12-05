"""Regression tests for publishing the generated dataset."""

import os
from importlib import import_module
from pathlib import Path

import pyarrow as pa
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


@pytest.mark.parametrize("failed_split", ["train", "valid"])
def test_overwrite_preserves_fully_failed_bag(tmp_path, monkeypatch, failed_split):
    repo = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(repo))
    generator = import_module("scripts.dataset.create_h5_dataset")
    names = {"train": "train", "train-empty": "train", "failing": failed_split}
    entries = [
        generator.BagEntry(bag, bag, "map", "car", "map", "v1", split)
        for bag, split in names.items()
    ]
    monkeypatch.setattr(generator, "discover_bags", lambda *_: entries)
    monkeypatch.setattr(
        generator,
        "load_vehicles_json",
        lambda _: {"car": generator.VehicleParameters(3.0, 4.8, 2.0, 2.8)},
    )
    indexes = tmp_path / "indexes"
    shards = tmp_path / "out"
    paths = [
        os.path.relpath(shards / generator.h5_relative_path(e), indexes)
        for e in entries
    ]
    new_rows = pa.table({"h5_path": [paths[0]] * 2, "frame": [41, 42]})
    results = iter(
        [
            generator.BagResult(new_rows, [], 2, 2, 2, 0, False, False),
            generator.BagResult(None, [], 0, 0, 0, 0, False, False),
            generator.BagResult(
                None, ["route was never observed"], 1, 1, 0, 1, False, False
            ),
        ]
    )

    class InlinePool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def map(self, _fn, _jobs, *, chunksize=1):
            return results

    monkeypatch.setattr(generator, "ProcessPoolExecutor", InlinePool)
    config = OmegaConf.load(repo / "configs/dataset/create_h5_dataset.yaml")
    config.root = str(tmp_path)
    config.output_root = str(shards)
    config.index_root = str(indexes)
    config.vehicles_json = str(tmp_path / "vehicles.json")
    config.overwrite = True
    config.backend = "t4scene"
    config.route_type = "ego_start"

    indexes.mkdir()
    old_index = indexes / f"{failed_split}.parquet"
    old_rows = pa.table({"h5_path": [paths[2]], "frame": [12]})
    if failed_split == "train":
        prior = pa.table({"h5_path": paths, "frame": [10, 11, 12]})
    else:
        prior = old_rows
    pq.write_table(prior, old_index)
    original_index = old_index.read_bytes()
    empty_shard, failed_shard = [indexes / path for path in paths[1:]]
    for path in (empty_shard, failed_shard):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"old shard")

    error = (
        "failed every frame"
        if failed_split == "train"
        else "no bag produced valid frames in valid"
    )
    with pytest.raises(RuntimeError, match=error):
        generator.main.__wrapped__(config)

    assert failed_shard.read_bytes() == b"old shard"
    assert not empty_shard.exists()
    expected = new_rows
    if failed_split == "train":
        expected = pa.concat_tables([new_rows, old_rows])
    else:
        assert old_index.read_bytes() == original_index
    assert pq.read_table(indexes / "train.parquet").equals(expected)
    assert (
        "failing: bag produced no valid frames"
        in next(indexes.glob("*.log")).read_text()
    )
