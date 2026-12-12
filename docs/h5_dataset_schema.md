# H5 Dataset Schema

This document describes H5 latest format version produced by
`scripts/dataset/create_h5_dataset.py`.

## Dataset layout

One source rosbag produces one `frames.h5` file. The rosbag directory hierarchy is
preserved below the configured output root. A split-level Parquet file indexes every
frame stored in those H5 shards.

```text
<output_root>/
├── <source rosbag hierarchy>/
│   └── frames.h5
└── indexes/
    ├── train.parquet
    ├── valid.parquet
    ├── auto.parquet
    └── excluded_from_pretraining/   (e.g. the index_root of a separate sft_train / sft_valid run)
        ├── sft_train.parquet
        └── sft_valid.parquet
```

Every H5 frame tensor uses `float32`. The first dimension, `N`, is the number of
valid frames generated from the source rosbag. Tensor coordinates are expressed in
the ego frame at `frame_time_ns`.

Replacement exports preserve the same rosbag hierarchy under a generation
directory in `<output_root>/.h5-generations/`. The Parquet `h5_path` continues to
resolve relative to the index directory.

## H5 root attributes

| Attribute | Description |
|---|---|
| `format` | `diffusion_planner_frame_dataset` |
| `format_version` | `7` |
| `producer` | T4Scene producer revision, absent on older shards from the legacy exporter |
| `generation_config_sha256` | T4Scene fingerprint for the exporter, native producer, sampling profile, and generation settings |
| `source_bag_path` | Source rosbag path relative to the scanned input root |
| `source_map_path` | Lanelet2 map path used for preprocessing |
| `source_sha256` | T4Scene fingerprint of source-relative bag/map file names, sizes, and modification times |
| `project_id` | Vehicle/project identifier |
| `area_map_id` | Map area identifier |
| `area_map_version_id` | Map version identifier |
| `split` | `train`, `valid`, `auto`, `sft_train`, or `sft_valid` |
| `num_frames` | Number of stored frames, `N` |
| `frame_interval_s` | Interval used when selecting frames |
| `pose_frame_id` | Source Odometry pose frame name |
| `traffic_light_timeout_s` | Effective maximum age from the selected T4Scene generation profile (recorded metadata) |
| `neighbor_observation_timeout_s` | Maximum age of the observation used to fill a track's future pose |
| `agent_width_offsets` | JSON `{"car": m, "truck": m, "bus": m}` added to the tracked vehicle box widths |
| `agent_front_extensions` | JSON `{"car": m, "truck": m, "bus": m}` added to the front of the tracked vehicle boxes (older files have neither attribute: nothing added) |
| `packed_frame_layout` | JSON `{"keys": [...], "shapes": [...]}` of the packed frame row |

Frame tensors use one frame per chunk, the HDF5 shuffle filter, and Zstandard
compression at level 3. Reading them requires the `hdf5plugin` package.

## H5 groups

```text
frames.h5
├── frames_packed      (N, row_size) float32: model inputs and training labels
└── metadata/
    └── frame-level scalar metadata
```

Every frame tensor below is stored in one row of `frames_packed`, chunked one frame
at a time (`chunks = (1, row_size)`), so a frame is read and decompressed at once.
The row concatenates the flattened tensors in the order and with the per-frame shapes
of the `packed_frame_layout` attribute (keys sorted by name); `row_size` is the sum of
their sizes. `diffusion_planner.data.h5_layout.PackedLayout` packs and unpacks rows.

Shards written before the packed layout store one dataset per tensor below a
`frames/` group instead, each chunked `(1, *per_frame_shape)`. They hold the same
tensors and still load through `read_frame`, but not for training. The packed layout
reads a frame with about half the CPU time and several times faster from a cold page
cache.

Read a frame with `diffusion_planner.data.h5_layout.read_frame(file, frame_index,
keys=...)`: it handles both layouts, checks the shard against its layout, and names
the file in every error. Training
(`PlannerDataset`) reads only packed shards with the default filters (shuffle + zstd),
straight from their compressed chunks (`h5_layout.TrimmedFrameReader`), which returns
the tensors of `read_frame` without each slot group's unused trailing slots; it
rejects any other shard.

### Model inputs

| Key | Shape | Layout |
|---|---:|---|
| `ego_agent_past` | `(N, 31, 7)` | `[x, y, cos_yaw, sin_yaw, velocity, steering_tire_angle, yaw_rate]` |
| `neighbor_agents_past` | `(N, 320, 31, 4)` | `[x, y, cos_yaw, sin_yaw]` |
| `agent_shape` | `(N, 320, 2)` | `[width, length]` |
| `agent_label` | `(N, 320, 3)` | One-hot `[vehicle, pedestrian, bicycle]` |
| `lanes` | `(N, 140, 20, 4)` | Lane geometry; see below |
| `lane_types` | `(N, 140, 20)` | Left and right boundary line types; see below |
| `lanes_speed_limit` | `(N, 140, 1)` | Speed limit in m/s; zero means unavailable |
| `lane_traffic_light_past` | `(N, 140, 31, 6)` | Lane-associated traffic-light history |
| `route_waypoints` | `(N, 25, 4)` | `[x, y, cos_yaw, sin_yaw]` of the route direction at points 5 m apart along the route, from the ego's projection on it; all-zero past the route end |
| `intersection_area` | `(N, 10, 40, 2)` | `[x, y]` |
| `stop_lines` | `(N, 30, 2, 2)` | Two `[x, y]` points per stop line |
| `road_borders` | `(N, 30, 20, 2)` | `[x, y]` polyline points |
| `goal_pose` | `(N, 4)` | `[x, y, cos_yaw, sin_yaw]` |
| `ego_shape` | `(N, 4)` | `[base_link_to_front, vehicle_length, vehicle_width, wheel_base]` |
| `turn_indicators` | `(N, 31)` | `TurnIndicatorsReport.report` history |

`steering_tire_angle` is `SteeringReport.steering_tire_angle` in radians from the
`steering_status` topic (`/vehicle/status/steering_status`), linearly interpolated on the
ego time grid and held at the edge values outside the message range.

### Lane geometry and type separation

`lanes` contains only point geometry. Its final dimension is:

| Index | Field |
|---:|---|
| 0 | Left-boundary `x` |
| 1 | Left-boundary `y` |
| 2 | Right-boundary `x` |
| 3 | Right-boundary `y` |

Boundary types are stored once per lane segment rather than repeated for every point:

```text
lane_types[..., 0:10]   = left-boundary type one-hot
lane_types[..., 10:20]  = right-boundary type one-hot
```

The ten type indices are:

| Index | Type |
|---:|---|
| 0 | `crosswalk` |
| 1 | `curbstone` |
| 2 | `guard_rail` |
| 3 | `line_thick` |
| 4 | `line_thin` |
| 5 | `pedestrian_marking` |
| 6 | `road_border` |
| 7 | `road_shoulder` |
| 8 | `virtual` |
| 9 | `zebra_marking` |

### Traffic-light encoding

The final dimension of every traffic-light tensor is:

| Index | Field |
|---:|---|
| 0 | Green |
| 1 | Amber |
| 2 | Red |
| 3 | Unknown or unavailable |
| 4 | White or no light |
| 5 | Arrow flag |

The first five entries form the color/state one-hot encoding. The arrow flag is an
additional binary attribute.

### Training labels

| Key | Shape | Layout |
|---|---:|---|
| `ego_agent_future` | `(N, 80, 7)` | `[x, y, cos_yaw, sin_yaw, velocity, steering_tire_angle, yaw_rate]` |
| `neighbor_agents_future` | `(N, 320, 80, 4)` | `[x, y, cos_yaw, sin_yaw]` |
| `turn_indicators_future` | `(N, 80)` | `TurnIndicatorsReport.report` future sequence |
| `lane_traffic_light_future` | `(N, 140, 80, 6)` | Future lane-associated traffic-light states |

Unused or unavailable padded elements are all-zero. For pose sequences, a valid pose
has a normalized yaw pair, so an all-zero pose is unambiguously invalid.

### Frame metadata

| Key | Shape | Dtype | Description |
|---|---:|---|---|
| `frame_time_ns` | `(N,)` | `int64` | Source frame timestamp in nanoseconds |
| `x`, `y`, `z` | `(N,)` each | `float64` | Ego position in the Odometry pose frame, in meters |
| `qx`, `qy`, `qz`, `qw` | `(N,)` each | `float64` | Ego orientation quaternion in the Odometry pose frame |
| `ego_speed_mps` | `(N,)` | `float32` | Ego longitudinal speed |
| `ego_yaw_rate_rps` | `(N,)` | `float32` | Ego yaw rate |
| `turn_indicator` | `(N,)` | `uint8` | Current `TurnIndicatorsReport.report` value |
| `num_objects` | `(N,)` | `int32` | Number of tracked objects at the frame |

## Parquet frame index

Each Parquet row addresses exactly one H5 frame.

| Column | Type | Description |
|---|---|---|
| `h5_path` | string | Relative POSIX path from the Parquet index directory to `frames.h5` |
| `frame_index` | int64 | Index into the first dimension of every H5 dataset |
| `frame_time_ns` | int64 | Source frame timestamp |
| `x`, `y`, `z` | float64 | Ego position in meters |
| `qx`, `qy`, `qz`, `qw` | float64 | Ego orientation quaternion |
| `pose_frame_id` | string | Source Odometry pose frame name |
| `ego_speed_mps` | float32 | Copied frame metadata |
| `ego_yaw_rate_rps` | float32 | Copied frame metadata |
| `turn_indicator` | uint8 | Copied frame metadata |
| `num_objects` | int32 | Copied frame metadata |
| `project_id` | string | Project identifier |
| `area_map_id` | string | Map area identifier |
| `area_map_version_id` | string | Map version identifier |
| `split` | string | Dataset split |

## Compatibility

Format version 7 stores the `lanes` points as the left and right boundary points
instead of the centerline and the boundary offsets, and replaces the route lanelet
tensors (`route_lanes`, `route_lane_types`, `route_lanes_speed_limit`,
`route_traffic_light_past`, `route_traffic_light_future`) with `route_waypoints`. The
training dataset only reads version 7 shards.

Format version 6 appends `wheel_base` to `ego_shape` and inserts `steering_tire_angle`
before `yaw_rate` in `ego_agent_past` and `ego_agent_future`. These change the tensor
shapes, so the training dataset only reads version 6 shards; regenerate older shards
with `overwrite=true`.

Format version 5 adds the ego pose (`x`, `y`, `z`, `qx`, `qy`, `qz`, `qw`) to
`metadata/` and the `pose_frame_id` attribute; the frame tensors are unchanged. The
training dataset therefore reads both version 4 and version 5 shards.
Building a Parquet index with `resume=true` needs the pose, so it only reuses version 5
shards; regenerate version 4 shards with `overwrite=true` to index them.

Format version 3 is incompatible with version 2 because lane geometry and boundary
types are stored in separate tensors. Such shards must be regenerated with
`overwrite=true`.
