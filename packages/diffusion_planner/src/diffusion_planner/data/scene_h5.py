"""Read ROS bags as T4Scene windows and build the raw inputs and labels stored in H5.

ROS and the native adapter are required at generation time. Reading existing H5
shards for training does not import either of them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np

SECOND_NS = 1_000_000_000
VEHICLE_LABELS = ("car", "truck", "bus")
TOPIC_COMPONENTS = {
    "kinematic_state": "odometry",
    "tracked_objects": "annotations",
    "turn_indicators": "indicator",
    "steering_status": "steering",
    "traffic_signals": "traffic_lights",
}


@dataclass(frozen=True)
class VehicleParameters:
    """Vehicle dimensions in metres, with the position of base_link at the rear axle."""

    base_link_to_front: float
    vehicle_length: float
    vehicle_width: float
    wheel_base: float


def _load_map(path: Path):
    import lanelet2  # pyright: ignore[reportMissingImports]
    import yaml

    import_module("autoware_lanelet2_extension_python.regulatory_elements")
    projection = import_module("autoware_lanelet2_extension_python.projection")
    from t4scene.data.map import MapData  # pyright: ignore[reportMissingImports]

    info = path.with_name("map_projector_info.yaml")
    nodes = ET.parse(path).getroot()
    points = nodes.findall("node")
    tags = {
        int(point.attrib["id"]): {
            tag.attrib["k"]: tag.attrib["v"] for tag in point.findall("tag")
        }
        for point in points
    }
    if info.is_file():
        details = yaml.safe_load(info.read_text())
        kind = details["projector_type"]
    else:
        details = {}
        # Autoware recognizes a legacy local map by zero GPS on every node.
        has_gps = any(
            float(p.attrib["lat"]) != 0.0 or float(p.attrib["lon"]) != 0.0
            for p in points
        )
        kind = "MGRS" if has_gps else "Local"
    local = kind in ("Local", "local")
    xy_scale = 1.0
    if local:
        projector = lanelet2.projection.MercatorProjector(lanelet2.io.Origin(0.0, 0.0))
        # Use local coordinates to assemble the topology even if the GPS tags are placeholders.
        for point in points:
            coordinates = tags[int(point.attrib["id"])]
            gps = projector.reverse(
                lanelet2.core.BasicPoint3d(
                    float(coordinates.get("local_x", 0.0)),
                    float(coordinates.get("local_y", 0.0)),
                    float(coordinates.get("ele", 0.0)),
                )
            )
            point.set("lat", repr(gps.lat))
            point.set("lon", repr(gps.lon))
        with TemporaryDirectory(prefix="diffusion-planner-local-osm-") as directory:
            osm = Path(directory) / "map.osm"
            ET.ElementTree(nodes).write(osm, encoding="utf-8")
            geometry, errors = lanelet2.io.loadRobust(str(osm), projector)
    else:
        projectors = {
            "MGRS": projection.MGRSProjector,
            "TransverseMercator": projection.TransverseMercatorProjector,
            "LocalCartesian": lanelet2.projection.LocalCartesianProjector,
            "LocalCartesianUTM": lanelet2.projection.UtmProjector,
        }
        if kind not in projectors:
            raise ValueError(f"Unsupported map projection {kind!r}: {path}")
        if kind == "MGRS":
            if not points:
                raise ValueError(f"MGRS projection needs OSM nodes: {path}")
            first = points[0].attrib
            projector = projection.MGRSProjector(
                lanelet2.io.Origin(float(first["lat"]), float(first["lon"]))
            )
            if details.get("mgrs_grid"):
                projector.setMGRSCode(details["mgrs_grid"])
        else:
            origin = details.get("map_origin", {})
            try:
                origin = lanelet2.io.Origin(
                    float(origin["latitude"]),
                    float(origin["longitude"]),
                    0.0,  # Autoware sets the map projection origin at zero altitude.
                )
            except KeyError as error:
                raise ValueError(f"Missing map origin for {kind}: {path}") from error
            projector = projectors[kind](origin)
            if kind == "TransverseMercator":
                # The Python binding fixes k0 at 0.9996. Both axes of the native
                # origin-relative projection are linear in k0; elevation is independent.
                scale = float(np.float32(details.get("scale_factor", 0.9996)))
                if not math.isfinite(scale) or scale <= 0:
                    raise ValueError(
                        f"Invalid TransverseMercator scale factor: {scale}"
                    )
                xy_scale = scale / 0.9996
        geometry, errors = lanelet2.io.loadRobust(str(path), projector)
    if errors:
        raise ValueError(f"Could not load Lanelet2 map {path}: {errors[:3]}")
    if local or xy_scale != 1.0:
        for point in geometry.pointLayer:
            if local:
                coordinates = tags[point.id]
                point.x = float(coordinates.get("local_x", 0.0))
                point.y = float(coordinates.get("local_y", 0.0))
            else:
                point.x *= xy_scale
                point.y *= xy_scale
        # The Lanelet2 layers index positions at insertion time.
        for lane in geometry.laneletLayer:
            lane.resetCache()
        rebuilt = lanelet2.core.LaneletMap()
        for layer in (
            "pointLayer",
            "lineStringLayer",
            "polygonLayer",
            "regulatoryElementLayer",
            "laneletLayer",
            "areaLayer",
        ):
            for item in getattr(geometry, layer):
                rebuilt.add(item)
        geometry = rebuilt
    if not all(
        math.isfinite(value)
        for point in geometry.pointLayer
        for value in (point.x, point.y, point.z)
    ):
        raise ValueError(f"Non-finite points in Lanelet2 map {path}")
    return MapData(
        geometry,
        global_origin_3d=np.eye(4),
        scope="full",
        has_elevation=bool(tags) and all("ele" in tag for tag in tags.values()),
    )


def _vehicle_classes() -> dict[str, int]:
    classification = import_module("autoware_perception_msgs.msg").ObjectClassification
    return {name: getattr(classification, name.upper()) for name in VEHICLE_LABELS}


def vehicle_box_offsets(expand: bool) -> tuple[dict[str, float], dict[str, float]]:
    """Return the width and front offsets recorded in each generated H5 shard."""
    if not expand:
        return dict.fromkeys(VEHICLE_LABELS, 0.0), dict.fromkeys(VEHICLE_LABELS, 0.0)
    from t4scene_generation import (  # pyright: ignore[reportMissingImports]
        LEGACY_VEHICLE_BOX_EXPANSION,
    )

    classes = _vehicle_classes()
    return (
        {
            name: LEGACY_VEHICLE_BOX_EXPANSION[label][0]
            for name, label in classes.items()
        },
        {
            name: LEGACY_VEHICLE_BOX_EXPANSION[label][1]
            for name, label in classes.items()
        },
    )


def _offsets(values: Mapping[str, float] | None) -> dict[str, float]:
    values = dict.fromkeys(VEHICLE_LABELS, 0.0) if values is None else dict(values)
    if set(values) != set(VEHICLE_LABELS) or any(
        not math.isfinite(value) or value < 0.0 for value in values.values()
    ):
        raise ValueError(
            "Box offsets must contain finite, non-negative car, truck and bus values"
        )
    return values


def validate_timeouts(
    traffic_light_timeout_s: float, neighbor_observation_timeout_s: float
) -> None:
    for name, value in (
        ("traffic_light_timeout_s", traffic_light_timeout_s),
        ("neighbor_observation_timeout_s", neighbor_observation_timeout_s),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative: {value}")


class RosbagFrameReader:
    """Read selected anchors and retain one adapter map context for the bag."""

    def __init__(
        self,
        bag_path: str | Path,
        map_path: str | Path,
        vehicle_spec: VehicleParameters,
        *,
        frame_interval_s: float = 0.1,
        traffic_light_timeout_s: float = 0.2,
        neighbor_observation_timeout_s: float = 0.3,
        agent_width_offsets: Mapping[str, float] | None = None,
        agent_front_extensions: Mapping[str, float] | None = None,
    ):
        import yaml
        from t4scene.data.ego import EgoShape  # pyright: ignore[reportMissingImports]
        from t4scene_generation import (  # pyright: ignore[reportMissingImports]
            SceneBuilder,
        )

        if not math.isfinite(frame_interval_s) or frame_interval_s < 1 / SECOND_NS:
            raise ValueError(
                "frame_interval_s must be finite and at least one nanosecond"
            )
        validate_timeouts(traffic_light_timeout_s, neighbor_observation_timeout_s)
        self.interval_ns = round(frame_interval_s * SECOND_NS)
        self.traffic_light_timeout_s = traffic_light_timeout_s
        self.neighbor_observation_timeout_s = neighbor_observation_timeout_s
        self.bag_path = Path(bag_path)
        self.map_path = Path(map_path)
        self._adapter = None
        self._map = None
        self._ego_shape = EgoShape(
            base_link_to_front=vehicle_spec.base_link_to_front,
            length=vehicle_spec.vehicle_length,
            width=vehicle_spec.vehicle_width,
            wheel_base=vehicle_spec.wheel_base,
            base_link_to_rear_axle=0.0,
        )
        profile = import_module("diffusion_planner_adapter").window_profile()
        configuration = yaml.safe_load(profile.read_text())
        grid = configuration["grid"]
        self.history_ns = grid["history_steps"] * grid["interval_ns"]
        self.future_ns = grid["future_steps"] * grid["interval_ns"]
        self.pose_frame_id = configuration["frames"]["scene"]
        width = _offsets(agent_width_offsets)
        front = _offsets(agent_front_extensions)
        expansion = {
            label: (width[name], front[name])
            for name, label in _vehicle_classes().items()
            if width[name] or front[name]
        }
        self.source = SceneBuilder.open_bag(
            self.bag_path, profile, box_expansion=expansion
        )
        self.odometry_ns = self.timestamps("odometry")

    def timestamps(self, component: str) -> np.ndarray:
        return np.asarray(
            self.source.observation_timestamps_ns(component), dtype=np.int64
        )

    def _prepare_map(self) -> None:
        if self._adapter is None:
            geometry = _load_map(self.map_path)
            self._adapter = import_module(
                "diffusion_planner_adapter"
            ).SceneInputBuilder(geometry)
            self._map = geometry

    def create_frame_record(self, frame_time_ns: int):
        """Use the preceding odometry stamp, rejecting a stale request or incomplete future."""
        from scipy.spatial.transform import Rotation

        index = np.searchsorted(self.odometry_ns, frame_time_ns, side="right") - 1
        if index < 0 or frame_time_ns - int(self.odometry_ns[index]) > self.interval_ns:
            raise ValueError(f"No recent ego odometry at or before {frame_time_ns}")
        anchor = int(self.odometry_ns[index])
        if anchor + self.future_ns > self.odometry_ns[-1]:
            raise ValueError(
                f"Ego odometry does not cover the future horizon at {anchor}"
            )
        self._prepare_map()
        scene = self.source.build_recorded_window(
            anchor, f"{self.bag_path.name}-{anchor}"
        )
        scene.map = self._map
        scene.global_origin_3d = np.eye(4)
        scene.ego.shape = self._ego_shape
        assert self._adapter is not None
        sample = self._adapter.build_training(
            scene,
            traffic_light_timeout_s=self.traffic_light_timeout_s,
            neighbor_observation_timeout_s=self.neighbor_observation_timeout_s,
            validate=False,  # The supported producer and native converter check fields they use.
        )

        pose = sample["ego_to_map"]
        quaternion = Rotation.from_matrix(pose[:3, :3]).as_quat()
        frame = scene.current_frame
        ego = frame.ego_status
        box_count = len(frame.annotations or ())
        # Preserve observed angle rate, which is not the model feature clipped at 0.95 rad/s.
        return {
            "frames": sample["tensors"],
            "metadata": {
                "frame_time_ns": np.int64(anchor),
                **dict(zip(("x", "y", "z"), pose[:3, 3], strict=True)),
                **dict(zip(("qx", "qy", "qz", "qw"), quaternion, strict=True)),
                "ego_speed_mps": np.float32(ego.longitudinal_speed),
                "ego_yaw_rate_rps": np.float32(
                    np.dot(ego.angular_velocity_3d, pose[:3, 2])
                ),
                "turn_indicator": np.uint8(ego.turn_indicator or 0),
                "num_objects": np.int32(box_count),
            },
            "pose_frame_id": self.pose_frame_id,
        }


class BagFrameGenerator:
    """Apply training curation and return H5 tensor batches incrementally."""

    def __init__(
        self,
        reader: RosbagFrameReader,
        *,
        min_travel_distance: float,
        topic_drop_thresholds: Mapping[str, float],
    ):
        self._reader = reader
        self._index = 0
        self.failed_frames = 0
        self.skipped = False
        self.all_frames = self.usable_frames = 0
        self.warnings: list[str] = []
        self.pose_frame_id = reader.pose_frame_id
        self._candidates = np.empty(0, dtype=np.int64)
        if not math.isfinite(min_travel_distance) or min_travel_distance < 0.0:
            raise ValueError("min_travel_distance must be finite and non-negative")
        unknown = set(topic_drop_thresholds) - set(TOPIC_COMPONENTS)
        if unknown:
            raise ValueError(
                f"Unknown topic in topic_drop_thresholds: {', '.join(sorted(unknown))}"
            )
        odometry = reader.odometry_ns
        if not odometry.size:
            return
        if min_travel_distance > 0.0:
            points = np.asarray(reader.source.odometry_positions(), dtype=np.float64)
            steps = np.diff(points[:, :2], axis=0)
            distance = np.hypot(steps[:, 0], steps[:, 1]).sum()
            if distance <= min_travel_distance:
                self.warnings.append(
                    f"bag traveled {distance:.2f} m, at or below min_travel_distance="
                    f"{min_travel_distance:g} m; skipped the entire bag"
                )
                self.skipped = True
                return

        timestamps = {
            name: odometry if part == "odometry" else reader.timestamps(part)
            for name, part in TOPIC_COMPONENTS.items()
        }
        route = reader.timestamps("route")
        anchors = np.asarray(
            reader.source.window_anchors(reader.interval_ns), dtype=np.int64
        )
        self.all_frames = len(anchors)
        needed = ("turn_indicators", "steering_status", "tracked_objects")
        if not route.size or any(not timestamps[key].size for key in needed):
            return
        first = (
            max(odometry[0], *(timestamps[name][0] for name in needed))
            + reader.history_ns
        )
        # The recorded window selects the route at the odometry receipt time.
        # The measurement-time anchor can precede an already available route.
        usable = (anchors >= first) & (anchors + reader.future_ns <= odometry[-1])
        self.usable_frames = int(usable.sum())

        for name, limit in topic_drop_thresholds.items():
            if not math.isfinite(limit) or limit <= 0:
                continue
            topic = reader.source.topic(TOPIC_COMPONENTS[name])
            timeline = timestamps[name]
            if not timeline.size:
                self.warnings.append(f"{topic} never published")
                usable.fill(False)
                continue
            limit_ns = round(limit * SECOND_NS)
            usable &= (anchors - reader.history_ns >= timeline[0]) & (
                anchors + reader.future_ns <= timeline[-1] + limit_ns
            )
            gaps = np.flatnonzero(np.diff(timeline) > limit_ns)
            for index in gaps:
                start, end = timeline[index : index + 2]
                self.warnings.append(
                    f"{topic} stopped publishing for {(end - start) / SECOND_NS:.2f} s "
                    f"at t={(start - odometry[0]) / SECOND_NS:.2f}-"
                    f"{(end - odometry[0]) / SECOND_NS:.2f} s; "
                    "frames whose history or future intersects the gap were skipped"
                )
            # Apply all overlapping topic gaps without checking each anchor against each gap.
            left = np.searchsorted(
                anchors, timeline[gaps] - reader.future_ns, side="right"
            )
            right = np.searchsorted(
                anchors, timeline[gaps + 1] + reader.history_ns, side="left"
            )
            exclusion = np.zeros(len(anchors) + 1, dtype=np.int64)
            np.add.at(exclusion, left, 1)
            np.add.at(exclusion, right, -1)
            usable &= np.cumsum(exclusion[:-1]) == 0
        self._candidates = anchors[usable]

    @property
    def num_candidates(self) -> int:
        return len(self._candidates)

    @property
    def done(self) -> bool:
        return self._index >= self.num_candidates

    def next_chunk(self, max_candidates: int):
        results = []
        until = min(self._index + max_candidates, self.num_candidates)
        if until > self._index:
            self._reader._prepare_map()
        for value in self._candidates[self._index : until]:
            anchor = int(value)
            try:
                results.append(self._reader.create_frame_record(anchor))
            except ValueError as error:
                self.failed_frames += 1
                self.warnings.append(f"frame {anchor} could not be created: {error}")
        self._index = until
        if not results:
            return {
                "frames": {},
                "metadata": {"frame_time_ns": np.empty(0, dtype=np.int64)},
            }
        return {
            group: {
                name: np.stack([result[group][name] for result in results])
                for name in results[0][group]
            }
            for group in ("frames", "metadata")
        }
