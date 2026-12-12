from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import yaml

from diffusion_planner.data.scene_h5 import (
    BagFrameGenerator,
    RosbagFrameReader,
    validate_neighbor_timeout,
)


def test_route_receipt_after_anchor_and_empty_rejected_chunk():
    # Route receipt can fall between the anchor's measurement and receipt.
    stamps = np.array([0, 100, 200], dtype=np.int64)
    reader = Mock(odometry_ns=stamps, history_ns=100, future_ns=100, interval_ns=100)
    reader.timestamps.side_effect = lambda key: (
        np.array([130]) if key == "route" else stamps
    )
    reader.source.window_anchors.return_value = stamps
    generator = BagFrameGenerator(
        reader, min_travel_distance=0.0, topic_drop_thresholds={}
    )
    assert generator.num_candidates == 1
    assert call("odometry") not in reader.timestamps.call_args_list

    # The window builder decides whether the route was visible. A malformed
    # route still counts as an unexpected frame failure.
    reader.create_frame_record.side_effect = ValueError("route has no segments")
    chunk = generator.next_chunk(16)
    reader.create_frame_record.assert_called_once_with(100)
    assert generator.done and generator.failed_frames == 1
    assert chunk["frames"] == {}
    assert chunk["metadata"]["frame_time_ns"].shape == (0,)


def test_window_without_active_route_is_skipped():
    stamps = np.array([0, 100, 200], dtype=np.int64)
    reader = Mock(odometry_ns=stamps, history_ns=100, future_ns=100, interval_ns=100)
    reader._map = object()
    reader.timestamps.return_value = stamps
    reader.source.window_anchors.return_value = stamps
    reader.source.frame.return_value = None
    reader.create_frame_record.side_effect = lambda anchor: (
        RosbagFrameReader.create_frame_record(reader, anchor)
    )
    generator = BagFrameGenerator(
        reader, min_travel_distance=0.0, topic_drop_thresholds={}
    )

    chunk = generator.next_chunk(16)

    reader.source.frame.assert_called_once_with(
        100,
        reader._map,
        reader._builder_param,
    )
    assert generator.done and generator.failed_frames == 0
    assert generator.warnings == []
    assert chunk["metadata"]["frame_time_ns"].shape == (0,)


@pytest.mark.parametrize("invalid", [-1.0, float("inf"), float("nan")])
def test_invalid_neighbor_timeout(invalid):
    with pytest.raises(ValueError, match="neighbor_observation_timeout_s"):
        validate_neighbor_timeout(invalid)


@pytest.mark.parametrize(
    "key,value",
    [
        ("mode", "range"),
        ("grid", {"interval_ns": 200000000}),
        ("frames", {"scene": "base_link", "body": "base_link"}),
    ],
)
def test_custom_profile_preserves_model_grid_and_frames(
    tmp_path, monkeypatch, key, value
):
    from diffusion_planner.data import scene_h5

    reference = {
        "mode": "window",
        "grid": {"interval_ns": 100000000, "history_steps": 36, "future_steps": 80},
        "frames": {"scene": "map", "body": "base_link"},
    }
    base = tmp_path / "default.yaml"
    base.write_text(yaml.safe_dump(reference))
    selected = tmp_path / "custom.yaml"
    selected.write_text(yaml.safe_dump({**reference, key: value}))
    native = Mock()
    adapter = SimpleNamespace(
        window_profile=lambda: base,
        RouteType=SimpleNamespace(EGO_START=0, SEGMENT_START=1),
        BuilderParam=lambda **_: None,
    )
    monkeypatch.setattr(
        scene_h5, "import_module",
        lambda name: native if name == "diffusion_planner_h5" else adapter,
    )
    with pytest.raises(ValueError, match="model grid and frames"):
        RosbagFrameReader(
            "bag", "map.osm", scene_h5.VehicleParameters(3.7, 4.5, 2.0, 2.8),
            generation_profile=selected,
        )
    native.RecordedBag.assert_not_called()
