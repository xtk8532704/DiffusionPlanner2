from unittest.mock import Mock, call

import numpy as np
import pytest

from diffusion_planner.data.scene_h5 import BagFrameGenerator, validate_timeouts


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

    # The window builder decides whether the route was visible. A rejected
    # candidate still produces a chunk the H5 writer can count.
    reader.create_frame_record.side_effect = ValueError("no active route")
    chunk = generator.next_chunk(16)
    reader.create_frame_record.assert_called_once_with(100)
    assert generator.done and generator.failed_frames == 1
    assert chunk["frames"] == {}
    assert chunk["metadata"]["frame_time_ns"].shape == (0,)


@pytest.mark.parametrize("invalid", [-1.0, float("inf"), float("nan")])
def test_invalid_timeouts(invalid):
    with pytest.raises(ValueError, match="traffic_light_timeout_s"):
        validate_timeouts(invalid, 0.0)
    with pytest.raises(ValueError, match="neighbor_observation_timeout_s"):
        validate_timeouts(0.0, invalid)
