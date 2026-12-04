# Diffusion Planner input adapter

Convert a T4Scene decision window to the 16 unbatched `float32` features for the
Diffusion Planner 7.0 vehicle model, including `route_waypoints` and four-value lane
boundary points. Use a 0.1 s grid with the current ego pose and at least 30
history rows, current longitudinal velocity and yaw rate, vehicle dimensions,
a loaded Lanelet2 map, a preferred route and a goal. Scene and map
registrations are applied per window. Supply identity registrations when they
already share a world frame.

The C++ converter takes a native Scene and a resolved Lanelet2 map. It selects
features and transforms coordinates. C++ callers explicitly normalize the
result. The optional Python binding calls the same converter and returns
normalized NumPy arrays by default.

## C++ converter

Build with a C++17 compiler, CMake, the installed T4Scene SDK, Lanelet2 Core,
Boost, Eigen3, xtensor and tl-expected. Set `CMAKE_PREFIX_PATH` to the install
prefixes of any dependencies outside the system search path. From the repository root:

```sh
cmake -S packages/diffusion_planner_adapter -B build/diffusion_planner -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build/diffusion_planner --parallel
cmake --install build/diffusion_planner
```

A colcon workspace can also build this CMake package with
`colcon build --packages-up-to diffusion_planner_adapter`.
The package installs two sampling profiles under `share/diffusion_planner_adapter/config`.
`online.yaml` follows the T4Scene online preset for Planning with monotonic
ingest and no future rows. `window.yaml` is for offline training and evaluation
with sorted observations and 80 future rows.

In a consumer project, call `find_package(diffusion_planner_adapter CONFIG REQUIRED)`
and link `diffusion_planner::adapter`. When a Lanelet2 map arrives, call
`auto context = planner::build_map_context(lanelet_map);` with its non-null
shared pointer. Pass `*context` to the following function for each decision
window that uses this map.

```cpp
#include <diffusion_planner_adapter/scene_input_builder.hpp>

namespace planner = diffusion_planner::adapter;

planner::SceneInputBuilderResult prepare_window(
  const t4scene::T4Scene & scene, const planner::LaneSegmentContext & context)
{
  auto result = planner::build_scene_input(scene, context);
  if (result) {
    planner::normalize_input_data(result->tensors);
  }
  return result;
}
```

`build_scene_input` returns raw features, selected track IDs and the ego-to-map
transform. On failure, `result.error()` describes the invalid input. The
inference caller supplies batching and the sampler's `initial_noise` tensor.

## Python for evaluation

Build the binding with the T4Scene C++ SDK (`-DT4SCENE_WITH_MAPS=ON`),
Python development headers and pybind11 2.12 or later.

For standalone evaluation, activate your Python environment and install
T4Scene v0.1.0 with its Lanelet2 bindings:

```sh
python -m pip install 't4scene[maps] @ git+https://github.com/tier4/T4Scene.git@v0.1.0' 'pybind11>=2.12'
```

### Install the Python binding

From the repository root, build and install into the active virtual environment.

```sh
cmake -S packages/diffusion_planner_adapter -B build/diffusion_planner_python \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$VIRTUAL_ENV" \
  -DDIFFUSION_PLANNER_ADAPTER_WITH_PYTHON=ON \
  -DPython3_EXECUTABLE="$VIRTUAL_ENV/bin/python" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build/diffusion_planner_python --parallel
cmake --install build/diffusion_planner_python
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

The dynamic loader must also be able to find the SDK and Lanelet2 libraries.
Use `diffusion_planner_adapter.window_profile()` to find the installed offline
sampling profile from Python.

### Convert a saved window

For maps with Autoware regulatory elements, register those types in native
Lanelet2 once per reader process before creating its first `SceneInputBuilder`.
In a ROS environment, import
`autoware_lanelet2_extension_python.regulatory_elements`. When using the
`simple-lanelet2` Python wheel, load the compatible native extension with
`ctypes` in each worker that reads Autoware maps.

```python
import ctypes

autoware_map_extension = ctypes.CDLL("libautoware_lanelet2_extension_lib.so")
```

Keep the library loaded for the worker's lifetime. Maps that use only standard
Lanelet2 elements can use the binding directly.

To convert a saved window, run the following Python script with the window's
Scene Protobuf as its first argument and its MapResource Protobuf as its second.
Register the map before decoding the Scene so the adapter receives loaded geometry.

```python
import sys
from pathlib import Path

from t4scene import T4Scene
from t4scene.protobuf import MapResourceStore, t4_scene_pb2
from diffusion_planner_adapter import SceneInputBuilder

scene_path, map_path = map(Path, sys.argv[1:])
resources = MapResourceStore()
resources.register(t4_scene_pb2.MapResource.FromString(map_path.read_bytes()))
message = t4_scene_pb2.T4Scene.FromString(scene_path.read_bytes())
scene = T4Scene.from_proto(message, map_resources=resources)

builder = SceneInputBuilder(scene.map)
result = builder.build(scene)
batch = {name: array[None, ...] for name, array in result["tensors"].items()}
print(batch["ego_agent_past"].shape)  # (1, 31, 7)
```

Decode further windows from the same map with the same `resources` and reuse
the builder. Rebuild the context when the geometry changes. Each window supplies
its own coordinate registration. The [Python adapter tests](tests/test_python_adapter.py)
also show how to construct a map and window in memory. Pass `normalize=False`
to `build()` for raw features.

When the dataset reader exposes the stored `LANELET2_OSM` resource that belongs
to the loaded geometry, pass it to `SceneInputBuilder(scene.map, map_resource=resource)`.
The builder verifies the resource digest and uses its bytes to create the native
context. The caller supplies geometry and resource from the same map entry.

Use `builder.build_batch(windows)` to process several windows that share this
map. It returns one result per window in input order. Decoded NumPy columns
are copied directly into the native converter, which assembles the batch
with the Python GIL released.

Set `validate=False` only for windows that have already passed SDK scene
validation. The C++ converter still checks the model input requirements.

With `scene.map.has_elevation = false`, all map features use the ego position
and heading in XY. Maps with elevation use the full pose and the same-level
filter for lane geometry, intersection areas, stop lines and road borders.

Both interfaces infer future traffic-light features from observations through
the decision anchor by default. Select `TrafficLightFuture::Recorded` in C++ or
`TrafficLightFuture.RECORDED` in Python to use 80 recorded future rows for traffic
lights. Other inputs do not read those future rows.

The Scene generator selects the groups available in each traffic-light row.
The adapter does not fill missing groups from other rows. It checks freshness
using each group's source timestamp, or the batch timestamp if the group has
no element timestamps. Source timestamps must agree within a group.
The bundled online and offline profiles retain traffic-light groups for up to
200 ms. A smaller `traffic_light_timeout_s` tightens that limit. To use older
observations, generate the Scene with a larger group age limit as well.
