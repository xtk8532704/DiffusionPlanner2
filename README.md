# Diffusion Planner

Diffusion Planner is an Autoware trajectory planner built with diffusion and flow
matching models. This repository contains the training pipeline, dataset tools,
and ONNX export tools. The Autoware ROS 2 inference node is maintained
separately in [Pilot.Auto Planning](https://github.com/tier4/pilot_auto_planning/tree/dev/universe/autoware_ml_planner).

## Components

| Path | Role |
| --- | --- |
| `packages/diffusion_planner/` | Model, dataset, and visualization library |
| `scripts/dataset/` | Rosbag-to-H5 dataset generation and checks |
| `scripts/train/` | Hydra-based training |
| `scripts/export/` | ONNX export and validation |
| `configs/` | Dataset and training configuration |
| `ros2_ws/src/diffusion_planner_h5/` | Native T4Scene rosbag input for H5 generation |
| `packages/diffusion_planner_adapter/` | DP2 feature and label generation from T4Scene windows |

The H5 exporter uses the standalone adapter to build DP2 model inputs and labels
from recorded T4Scene windows.

## Setup

Python packages use a shared [uv](https://docs.astral.sh/uv/) workspace. From the
repository root, install them with:

```bash
uv sync
```

The locked torch is the CUDA 13 build. It needs an NVIDIA driver 580 or newer and a Turing
(sm_75) or newer GPU; Maxwell, Pascal and Volta (e.g. V100) are not supported.

Dataset generation also requires the [ROS 2 exporter build](#build-the-t4scene-exporter).

## Dataset

Generate one `frames.h5` shard per rosbag and one Parquet frame index per
split (written to `indexes/<split>.parquet`). `splits` selects any of `train`,
`valid`, `auto`, `sft_train`, `sft_valid` and defaults to `[train,valid]`:

```bash
source ros2_ws/install/setup.bash
uv run --no-sync python scripts/dataset/create_h5_dataset.py \
  root=/data/rosbags \
  output_root=/data/diffusion_planner_h5 \
  vehicles_json=/path/to/vehicles.json
```

`sft_train` / `sft_valid` hold the bags labeled `dp:sft_training` /
`dp:sft_validation`: a site-specific way of driving (e.g. always stopping at a
crosswalk with nobody on it) that only the SFT for that site may learn, not the
pretraining. Convert them in a separate run with an `index_root` of their own, e.g.
`'splits=[sft_train,sft_valid]' index_root=<output_root>/indexes/excluded_from_pretraining`,
so that their indexes stay apart from those the pretraining reads.

The Parquet index includes the ego pose in the Odometry pose frame as
`x`, `y`, `z`, `qx`, `qy`, `qz`, and `qw`. The `pose_frame_id` column records
the source frame name; positions are in meters and quaternion components are
unitless.

Configuration is defined in `configs/dataset/create_h5_dataset.yaml`. Completed H5
shards are reused when an interrupted index build is resumed.

`vehicles_json` has no default and names a json of ego dimensions per project id:

```json
{"my_vehicle": {"ego_wheel_base": 2.79, "ego_front_overhang": 0.93,
                "ego_length": 4.77, "ego_width": 1.83}}
```

measured the way a rosbag-to-npz converter states them, from the rear axle, so
`base_link_to_front` is `ego_wheel_base + ego_front_overhang`.

Inspect loading performance with:

```bash
uv run --package diffusion-planner python scripts/dataset/check_dataset.py \
  /data/diffusion_planner_h5/indexes/train.parquet \
  --jobs 32
```

The dataset format is documented in `docs/h5_dataset_schema.md`.

### Build the T4Scene exporter

Use `route_type=segment_start` (the default) or `route_type=ego_start` (the
ego projection). Match the route option used by inference for the model you
are training.

Use the ROS distribution's Python. The following commands use Humble and the
released T4Scene v1.0.0 pinned in the ROS manifest, with its
[generation prerequisites](https://github.com/tier4/T4Scene/tree/v1.0.0/ros2/t4scene_generation)
installed.

```bash
source /opt/ros/humble/setup.bash
uv sync --python /usr/bin/python3
uv pip install "pybind11>=2.12"
mkdir -p ros2_ws/src
vcs import ros2_ws/src --input ros2_ws/diffusion_planner.repos
(
  cd ros2_ws
  colcon build --base-paths src ../packages/diffusion_planner_adapter \
    --packages-up-to diffusion_planner_h5 \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    -DT4SCENE_WITH_MAPS=ON -DT4SCENE_GENERATION_PYTHON=ON \
    -DDIFFUSION_PLANNER_ADAPTER_WITH_PYTHON=ON \
    "-Dpybind11_DIR=$(../.venv/bin/python -m pybind11 --cmakedir)" \
    -DPython3_EXECUTABLE=/usr/bin/python3
)
source ros2_ws/install/setup.bash
source .venv/bin/activate
uv pip install ros2_ws/src/deps/T4Scene
```

The ROS workspace installs the native rosbag binding alongside the adapter.
The manifest imports only the repositories needed for H5 export. Run the H5
writer from the active environment. Existing format-7 datasets remain readable
for training.

The T4Scene generator samples a 3.6-second history grid. The model receives
30 history rows and the anchor at 10 Hz. The existing tracking resampling
profile lets an observation before the start of the grid support an early
tensor row. The adapter carries forward the last observed pose through
history gaps for tracks selected at the anchor. The recorded-window SDK keeps
its existing anchor selection, receipt cutoff for inputs, and future-label
sampling.

T4Scene controls observation sampling through its window profile. To use a custom
profile, pass `generation_profile=/path/to/window.yaml`; set the traffic-light
validity in `resampling.traffic_lights.max_age_ns` in that file (for example,
`300000000` for 300 ms). The default uses the adapter's installed model profile.
Keep the installed profile's window mode, model grid and coordinate frames; those
are part of the adapter's tensor contract. Use the same sampling policy for training
and inference. The exporter takes one snapshot of the profile for all workers.
Resume checks the contents, so moving an unchanged file is safe. H5 metadata
records the effective traffic-light age.

T4Scene export writes `<split>.failed-bags.json` next to the Parquet index.
It skips recordings that cannot be read (missing required inputs, an incompatible
topic type or serialization format, or a truncated or inconsistent file) and
records their paths and failure reasons. Failed bags are omitted from the new
index. Any other error stops the export at once: queued bags are cancelled, the
running workers are stopped, and the failures seen so far go to
`<split>.failed-bags.partial.json`. Resume checks complete shards against the
producer and settings. A shard whose bag, map or map projector configuration
changed in size or modification time since it was written is generated again.
The warnings of an export go to a log named `<date>-<pid>.log` in the index
directory.

If one split produces no valid frames, the other splits are published, the export
closes, and the command exits with an error. Run the failed split on its own.

An export started with `overwrite=true` writes replacement shards to a new
directory under `.h5-generations/`. The old index can still be used during the
export, and its shards are retained after publication. Nothing deletes older
generations, so remove a generation directory yourself once no index refers to
it. A killed worker can leave a `*.frames.h5.incomplete` file, which the next run
of that bag replaces. To resume an interrupted
export, use the same inputs and settings with `overwrite=false resume=true`.
Each worker holds the configured observations for one bag.
Set `jobs` according to available memory and recording length.

### Validation data generation

Use `RosbagFrameReader.create_frame_record()` to construct native inputs, labels
and pose metadata at a selected timestamp.
Validation selection, route windows and H5 publication are managed outside this repository.

## Training

Training is configured with Hydra under `configs/train/` and logs runs to Weights &
Biases.

```bash
source ros2_ws/install/setup.bash
uv run --package diffusion-planner python scripts/train/train.py \
  experiment_name=my_experiment \
  dataloader.dataset.parquet_path=/data/diffusion_planner_h5/indexes/train.parquet
```

Checkpoints are written to `checkpoints/` by default. Dataset tensors already contain
the preprocessed map, agent, route, and vehicle-shape features; training does not read
rosbags directly.

## ONNX and Autoware

Export a checkpoint for runtime inference with:

```bash
uv run --package diffusion-planner python scripts/export/export_onnx.py \
  checkpoints/<checkpoint>
```

The exporter validates the generated ONNX models with ONNX Runtime. For ROS 2 node
parameters, topics, model compatibility, and launch instructions, see the
[Autoware inference node README](https://github.com/tier4/pilot_auto_planning/blob/dev/universe/autoware_ml_planner/README.md).
