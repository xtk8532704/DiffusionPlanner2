"""Exercise native neighbor sampling through the H5 exporter on a recorded bag."""

import json
from importlib import import_module
from pathlib import Path

import h5py
import pytest
import yaml
from omegaconf import OmegaConf

from diffusion_planner.data.h5_layout import read_frame


@pytest.mark.parametrize(
    "route_type,first_waypoint,light_timeout",
    [("ego_start", 0.0, None), ("segment_start", -10.0, 0.05), ("segment_start", -10.0, 0.3)],
)
def test_recorded_window_sampling(
    tmp_path, monkeypatch, route_type, first_waypoint, light_timeout
):
    pytest.importorskip("diffusion_planner_h5")
    rosbag = pytest.importorskip("rosbag2_py")
    perception = pytest.importorskip("autoware_perception_msgs.msg")
    planning = pytest.importorskip("autoware_planning_msgs.msg")
    vehicle = pytest.importorskip("autoware_vehicle_msgs.msg")
    nav = pytest.importorskip("nav_msgs.msg")
    serialization = pytest.importorskip("rclpy.serialization")

    repo = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(repo))
    generator = import_module("scripts.dataset.create_h5_dataset")
    root = tmp_path / "recordings"
    area = root / "area"
    bag = area / "train/2026-12-06/00-00-00"
    bag.parent.mkdir(parents=True)
    writer = rosbag.SequentialWriter()
    writer.open(
        rosbag.StorageOptions(uri=str(bag), storage_id="sqlite3"),
        rosbag.ConverterOptions("", ""),
    )
    topic_ids = {"id": 0} if hasattr(rosbag.TopicMetadata, "id") else {}
    topics = {}
    observations = []

    def record(topic, message, receipt):
        if topic not in topics:
            message_type = type(message)
            topics[topic] = message_type
            writer.create_topic(
                rosbag.TopicMetadata(
                    name=topic,
                    type=f"{message_type.__module__.split('.')[0]}/msg/{message_type.__name__}",
                    serialization_format="cdr",
                    **topic_ids,
                )
            )
        observations.append((receipt, topic, serialization.serialize_message(message)))

    def stamp(time, ns):
        time.sec, time.nanosec = divmod(ns, 10**9)

    interval = 100_000_000
    anchor = 60 * interval
    for index in range(141):
        time = index * interval
        odom = nav.Odometry()
        odom.header.frame_id = "map"
        odom.child_frame_id = "base_link"
        stamp(odom.header.stamp, time)
        odom.pose.pose.orientation.w = 1.0
        record("/localization/kinematic_state", odom, time + 40_000_000)

        steering = vehicle.SteeringReport()
        stamp(steering.stamp, time)
        record("/vehicle/status/steering_status", steering, time)

        indicator = vehicle.TurnIndicatorsReport()
        stamp(indicator.stamp, time)
        record("/vehicle/status/turn_indicators_status", indicator, time)

    earlier_odom = nav.Odometry()
    earlier_odom.header.frame_id = "map"
    earlier_odom.child_frame_id = "base_link"
    stamp(earlier_odom.header.stamp, anchor)
    earlier_odom.pose.pose.position.x = -10.0
    earlier_odom.pose.pose.orientation.w = 1.0
    record("/localization/kinematic_state", earlier_odom, anchor + 10_000_000)

    lane = planning.LaneletPrimitive(id=5, primitive_type="lane")
    route = planning.LaneletRoute(
        segments=[planning.LaneletSegment(preferred_primitive=lane, primitives=[lane])]
    )
    route.header.frame_id = "map"
    route.start_pose.orientation.w = 1.0
    route.goal_pose.orientation.w = 1.0
    route.goal_pose.position.x = 20.0
    record("/planning/mission_planning/route", route, 1)

    lights = perception.TrafficLightGroupArray()
    lights.traffic_light_groups = [
        perception.TrafficLightGroup(
            traffic_light_group_id=21,
            elements=[
                perception.TrafficLightElement(
                    color=perception.TrafficLightElement.RED,
                    shape=perception.TrafficLightElement.CIRCLE,
                    confidence=1.0,
                )
            ],
        )
    ]
    stamp(lights.stamp, anchor - 250_000_000)
    record("/perception/traffic_light_recognition/traffic_signals", lights, anchor - 200_000_000)

    for measured, received, x in (
        (2 * 10**9, 2 * 10**9, 6.0),
        (2 * 10**9, anchor + 50_000_000, 97.0),  # Late correction for the same stamp.
        (anchor, anchor + 30_000_000, 8.0),
        (anchor + interval, anchor + interval + 30_000_000, 9.0),
    ):
        obj = perception.TrackedObject()
        obj.classification = [
            perception.ObjectClassification(
                label=perception.ObjectClassification.CAR, probability=1.0
            )
        ]
        obj.kinematics.orientation_availability = obj.kinematics.AVAILABLE
        pose = obj.kinematics.pose_with_covariance.pose
        pose.position.x = x
        pose.orientation.w = 1.0
        obj.shape.dimensions.x = 4.0
        obj.shape.dimensions.y = 2.0
        obj.shape.dimensions.z = 1.5
        objects = perception.TrackedObjects(objects=[obj])
        objects.header.frame_id = "map"
        stamp(objects.header.stamp, measured)
        record("/perception/object_recognition/tracking/objects", objects, received)

    for receipt, topic, data in sorted(observations):
        writer.write(topic, data, receipt)
    writer = None

    incompatible = bag.with_name("00-00-01")
    writer = rosbag.SequentialWriter()
    writer.open(
        rosbag.StorageOptions(uri=str(incompatible), storage_id="sqlite3"),
        rosbag.ConverterOptions("", ""),
    )
    writer.create_topic(
        rosbag.TopicMetadata(
            name="/localization/kinematic_state",
            type="autoware_vehicle_msgs/msg/SteeringReport",
            serialization_format="cdr",
            **topic_ids,
        )
    )
    writer.write(
        "/localization/kinematic_state",
        serialization.serialize_message(vehicle.SteeringReport()),
        1,
    )
    writer = None
    for recording in (bag, incompatible):
        (recording / "log_file_info.json").write_text(
            '{"project_id": "car", "area_map_id": "area", "area_map_version_id": "v1"}'
        )
    map_dir = area / "map/v1"
    map_dir.mkdir(parents=True)
    (map_dir / "lanelet2_map.osm").write_text(
        """<osm version="0.6">
  <node id="1" lat="0" lon="0"><tag k="local_x" v="-10"/><tag k="local_y" v="2"/></node>
  <node id="2" lat="0" lon="0"><tag k="local_x" v="30"/><tag k="local_y" v="2"/></node>
  <node id="3" lat="0" lon="0"><tag k="local_x" v="-10"/><tag k="local_y" v="-2"/></node>
  <node id="4" lat="0" lon="0"><tag k="local_x" v="30"/><tag k="local_y" v="-2"/></node>
  <way id="11"><nd ref="1"/><nd ref="2"/></way>
  <way id="12"><nd ref="3"/><nd ref="4"/></way>
  <relation id="5">
    <member type="way" ref="11" role="left"/><member type="way" ref="12" role="right"/>
    <member type="relation" ref="21" role="regulatory_element"/>
    <tag k="type" v="lanelet"/><tag k="subtype" v="road"/>
  </relation>
  <relation id="21">
    <member type="way" ref="11" role="refers"/>
    <tag k="type" v="regulatory_element"/><tag k="subtype" v="traffic_light"/>
  </relation>
</osm>"""
    )
    vehicles = tmp_path / "vehicles.json"
    vehicles.write_text(
        '{"car": {"ego_wheel_base": 2.8, "ego_front_overhang": 0.9, '
        '"ego_length": 4.5, "ego_width": 2.0}}'
    )
    output = tmp_path / "h5"
    config = OmegaConf.load(repo / "configs/dataset/create_h5_dataset.yaml")
    profile = None
    if light_timeout is not None:
        adapter = import_module("diffusion_planner_adapter")
        sampling = yaml.safe_load(adapter.window_profile().read_text())
        sampling["resampling"]["traffic_lights"]["max_age_ns"] = round(light_timeout * 1e9)
        profile = tmp_path / "window.yaml"
        profile.write_text(yaml.safe_dump(sampling))
    config.merge_with(
        {
            "route_type": route_type,
            "generation_profile": None if profile is None else str(profile),
            "root": str(root),
            "output_root": str(output),
            "vehicles_json": str(vehicles),
            "jobs": 1,
            "splits": ["train"],
            "frame_interval": {"train": 6.0},
            "min_travel_distance": 0.0,
            "topic_drop_thresholds": dict.fromkeys(config.topic_drop_thresholds, 0.0),
        }
    )
    generator.main.__wrapped__(config)
    assert json.loads((output / "indexes/train.failed-bags.json").read_text()) == [
        {
            "bag_path": incompatible.relative_to(root).as_posix(),
            "reason": "unexpected type or serialization format on /localization/kinematic_state",
        }
    ]

    with h5py.File(output / bag.relative_to(root) / "frames.h5") as shard:
        assert shard["metadata/frame_time_ns"][:].tolist() == [anchor]
        assert shard["metadata/x"][:].tolist() == [0.0]
        assert shard["metadata/num_objects"][:].tolist() == [1]
        assert shard["metadata/ego_speed_mps"][:].tolist() == [0.0]
        assert shard["metadata/ego_yaw_rate_rps"][:].tolist() == [0.0]
        assert shard.attrs["route_type"] == route_type
        assert shard.attrs["traffic_light_timeout_s"] == (
            0.2 if light_timeout is None else light_timeout
        )
        tensors = read_frame(shard, 0)
    current_lights = tensors["lane_traffic_light_past"][:, -1]
    if light_timeout == 0.3:
        assert current_lights[:, 2].sum() > 0  # A 250-ms-old red is still visible.
    else:
        assert not current_lights[:, :3].any()
        assert current_lights[0, 3] == 1  # The same report becomes Unknown at 200/50 ms.
    assert tensors["route_waypoints"][0, 0] == pytest.approx(first_waypoint)
    history = tensors["neighbor_agents_past"]
    assert history.shape[1] == 31
    assert history[0, 0, 0] == pytest.approx(
        6.0
    )  # 3.0 s grid row uses the 2.0 s observation.
    assert history[0, 29, 0] == pytest.approx(
        6.0
    )  # Carry through the gap before the anchor.
    assert history[0, -1, 0] == pytest.approx(8.0)
    assert tensors["neighbor_agents_future"][0, 0, 0] == pytest.approx(9.0)
    future_lights = tensors["lane_traffic_light_future"]
    assert future_lights[0, :, 3].all()  # At least 350 ms old throughout the future.
