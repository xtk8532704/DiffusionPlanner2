from unittest.mock import Mock, call

import numpy as np
import pytest

from diffusion_planner.data.scene_h5 import (
    BagFrameGenerator,
    RosbagFrameReader,
    validate_timeouts,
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
        reader.traffic_light_timeout_s,
        reader.neighbor_observation_timeout_s,
    )
    assert generator.done and generator.failed_frames == 0
    assert generator.warnings == []
    assert chunk["metadata"]["frame_time_ns"].shape == (0,)


@pytest.mark.parametrize("invalid", [-1.0, float("inf"), float("nan")])
def test_invalid_timeouts(invalid):
    with pytest.raises(ValueError, match="traffic_light_timeout_s"):
        validate_timeouts(invalid, 0.0)
    with pytest.raises(ValueError, match="neighbor_observation_timeout_s"):
        validate_timeouts(0.0, invalid)
