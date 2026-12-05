// Copyright 2026 TIER IV, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef DIFFUSION_PLANNER_ADAPTER__PYTHON_SCENE_HPP_
#define DIFFUSION_PLANNER_ADAPTER__PYTHON_SCENE_HPP_

#include <t4_scene/scene.hpp>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace diffusion_planner::adapter
{
namespace py = pybind11;

// The SDK codec handles other representations (e.g. Torch-backed records and
// numeric coercions). This projection only takes already-decoded columns.
struct UseSceneCodec
{
};

class PythonSceneReader
{
public:
  PythonSceneReader() : masked_array_(py::module_::import("numpy.ma").attr("MaskedArray")) {}

  t4scene::T4Scene read(const py::handle & scene, const std::string & map_sha256) const
  {
    t4scene::T4Scene result;
    const auto metadata = scene.attr("scene_metadata");
    result.scene_metadata.scene_id = metadata.attr("scene_id").cast<std::string>();
    result.scene_metadata.recording_id =
      metadata.attr("recording_id").cast<std::optional<std::string>>();
    result.scene_metadata.tags = metadata.attr("tags").cast<std::vector<std::string>>();
    result.current_index = scene.attr("current_index").cast<uint64_t>();
    result.timestamps_ns = required_column<int64_t>(scene, "timestamps_ns", {}, false);
    result.frame_indices = column<int64_t>(scene, "frame_indices", {}, false);
    result.start_poses_3d = column<double>(scene, "start_poses_3d", {4, 4});
    result.goal_poses_3d = column<double>(scene, "goal_poses_3d", {4, 4});
    result.global_origin_3d = registration(scene);
    result.ego = block(scene, "ego", &PythonSceneReader::ego);
    result.annotations = block(scene, "annotations", &PythonSceneReader::annotations);
    result.traffic_lights = block(scene, "traffic_lights", &PythonSceneReader::traffic_lights);
    result.routes = block(scene, "routes", &PythonSceneReader::routes);
    result.map = block(scene, "map", &PythonSceneReader::map);
    if (result.map) {
      result.map->sha256 = map_sha256;
    }
    return result;
  }

private:
  template <typename T>
  std::optional<T> block(
    const py::handle & parent, const char * field,
    T (PythonSceneReader::*convert)(const py::handle &) const) const
  {
    const auto value = parent.attr(field);
    return value.is_none() ? std::nullopt : std::optional<T>((this->*convert)(value));
  }

  template <typename T>
  t4scene::Array<T> copy_column(
    const py::handle & value, std::initializer_list<uint64_t> trailing, bool allow_mask) const
  {
    const auto array = contiguous<T>(value);
    const std::vector<uint64_t> shape(array.shape(), array.shape() + array.ndim());
    if (
      shape.size() != trailing.size() + 1 ||
      !std::equal(trailing.begin(), trailing.end(), shape.begin() + 1)) {
      throw UseSceneCodec{};
    }
    t4scene::Array<T> result(shape);
    if (result.size()) {
      if constexpr (std::is_same_v<T, bool>) {
        const auto * bytes = static_cast<const uint8_t *>(array.data());
        std::transform(bytes, bytes + result.size(), result.mutable_data(), [](uint8_t byte) {
          return byte != 0;
        });
      } else {
        std::memcpy(result.mutable_data(), array.data(), result.size() * sizeof(T));
      }
    }
    if (py::isinstance(value, masked_array_)) {
      const auto mask = value.attr("mask");
      if (py::isinstance<py::array>(mask)) {
        const auto flat = contiguous<bool>(mask);
        if (
          flat.ndim() != array.ndim() ||
          !std::equal(flat.shape(), flat.shape() + flat.ndim(), array.shape())) {
          throw UseSceneCodec{};
        }
        std::vector<uint8_t> missing(result.size());
        const auto * bytes = static_cast<const uint8_t *>(flat.data());
        for (size_t i = 0; i < missing.size(); ++i) {
          missing[i] = bytes[i] != 0;
        }
        if (!allow_mask && std::find(missing.begin(), missing.end(), 1) != missing.end()) {
          throw UseSceneCodec{};
        }
        result.set_mask(std::move(missing));
      } else if (mask.cast<bool>()) {
        throw UseSceneCodec{};
      }
    }
    return result;
  }

  template <typename T>
  static py::array contiguous(const py::handle & value)
  {
    if (
      !py::isinstance<py::array>(value) ||
      !py::reinterpret_borrow<py::array>(value).dtype().equal(py::dtype::of<T>())) {
      throw UseSceneCodec{};
    }
    const auto array = py::array::ensure(value, py::array::c_style);
    if (!array) {
      throw UseSceneCodec{};
    }
    return array;
  }

  template <typename T>
  std::optional<t4scene::Array<T>> column(
    const py::handle & parent, const char * field, std::initializer_list<uint64_t> trailing = {},
    bool allow_mask = true) const
  {
    const auto value = parent.attr(field);
    if (value.is_none()) {
      return std::nullopt;
    }
    return copy_column<T>(value, trailing, allow_mask);
  }

  template <typename T>
  t4scene::Array<T> required_column(
    const py::handle & parent, const char * field, std::initializer_list<uint64_t> trailing,
    bool allow_mask) const
  {
    return copy_column<T>(parent.attr(field), trailing, allow_mask);
  }

  std::optional<t4scene::Transform3D> registration(const py::handle & parent) const
  {
    const auto value = parent.attr("global_origin_3d");
    if (value.is_none()) {
      return std::nullopt;
    }
    if (py::isinstance(value, masked_array_)) {
      throw UseSceneCodec{};
    }
    const auto array = contiguous<double>(value);
    if (array.ndim() != 2 || array.shape(0) != 4 || array.shape(1) != 4) {
      throw UseSceneCodec{};
    }
    t4scene::Transform3D result;
    std::memcpy(result.data(), array.data(), result.size() * sizeof(double));
    if (result[12] != 0.0 || result[13] != 0.0 || result[14] != 0.0 || result[15] != 1.0) {
      throw UseSceneCodec{};
    }
    return result;
  }

  t4scene::EgoSequence ego(const py::handle & value) const
  {
    t4scene::EgoSequence out;
    const auto shape = value.attr("shape");
    if (!shape.is_none()) {
      auto & geometry = out.shape.emplace();
      geometry.length = shape.attr("length").cast<std::optional<double>>();
      geometry.width = shape.attr("width").cast<std::optional<double>>();
      geometry.wheel_base = shape.attr("wheel_base").cast<std::optional<double>>();
      geometry.base_link_to_front = shape.attr("base_link_to_front").cast<std::optional<double>>();
      geometry.base_link_to_rear_axle =
        shape.attr("base_link_to_rear_axle").cast<std::optional<double>>();
    }
    out.available = column<bool>(value, "available", {}, false);
    out.tire_steering_angles = column<double>(value, "tire_steering_angles");
    out.steering_wheel_angles = column<double>(value, "steering_wheel_angles");
    out.turn_indicators = column<int64_t>(value, "turn_indicators");
    out.poses_3d = column<double>(value, "poses_3d", {4, 4});
    out.odometry_timestamps_ns = column<int64_t>(value, "odometry_timestamps_ns");
    out.acceleration_timestamps_ns = column<int64_t>(value, "acceleration_timestamps_ns");
    out.tire_steering_timestamps_ns = column<int64_t>(value, "tire_steering_timestamps_ns");
    out.steering_wheel_timestamps_ns = column<int64_t>(value, "steering_wheel_timestamps_ns");
    out.turn_indicator_timestamps_ns = column<int64_t>(value, "turn_indicator_timestamps_ns");
    out.accelerations_3d = column<double>(value, "accelerations_3d", {3});
    out.position_covariances_3d = column<double>(value, "position_covariances_3d", {3, 3});
    out.velocities_3d = column<double>(value, "velocities_3d", {3});
    out.angular_velocities_3d = column<double>(value, "angular_velocities_3d", {3});
    return out;
  }

  template <typename Group>
  Group object_group(const py::handle & value) const
  {
    Group out;
    out.positions = column<double>(value, "positions", {3});
    out.headings = column<double>(value, "headings");
    out.velocities = column<double>(value, "velocities", {2});
    out.accelerations = column<double>(value, "accelerations", {2});
    out.labels = column<int64_t>(value, "labels");
    out.orientations = column<double>(value, "orientations", {4});
    if constexpr (std::is_same_v<Group, t4scene::PolygonAnnotations>) {
      out.vertices = column<double>(value, "vertices", {2}, false);
      out.offsets = column<int64_t>(value, "offsets", {}, false);
      out.footprint_available = column<bool>(value, "footprint_available", {}, false);
      out.heights = column<double>(value, "heights");
    } else {
      out.dimensions = column<double>(value, "dimensions", {3});
    }
    const auto ids = value.attr("track_ids");
    if (!ids.is_none()) {
      if (py::isinstance(ids, masked_array_)) {
        throw UseSceneCodec{};
      }
      auto & tracks = out.track_ids.emplace();
      tracks.reserve(py::len(ids));
      for (const auto id : ids) {
        if (!id.is_none() && !py::isinstance<py::str>(id)) {
          throw UseSceneCodec{};
        }
        tracks.push_back(id.cast<std::optional<std::string>>());
      }
    }
    return out;
  }

  t4scene::AnnotationSequence annotations(const py::handle & value) const
  {
    t4scene::AnnotationSequence out;
    out.available = required_column<bool>(value, "available", {}, false);
    out.timestamps_ns = column<int64_t>(value, "timestamps_ns");
    out.box_offsets = column<int64_t>(value, "box_offsets", {}, false);
    out.cylinder_offsets = column<int64_t>(value, "cylinder_offsets", {}, false);
    out.polygon_offsets = column<int64_t>(value, "polygon_offsets", {}, false);
    const auto values = value.attr("values");
    out.values.timestamp_ns = values.attr("timestamp_ns").cast<std::optional<int64_t>>();
    out.values.boxes =
      block(values, "boxes", &PythonSceneReader::object_group<t4scene::BoxAnnotations>);
    out.values.cylinders =
      block(values, "cylinders", &PythonSceneReader::object_group<t4scene::CylinderAnnotations>);
    out.values.polygons =
      block(values, "polygons", &PythonSceneReader::object_group<t4scene::PolygonAnnotations>);
    return out;
  }

  t4scene::TrafficLightSequence traffic_lights(const py::handle & value) const
  {
    t4scene::TrafficLightSequence out;
    out.available = required_column<bool>(value, "available", {}, false);
    out.group_offsets = required_column<int64_t>(value, "group_offsets", {}, false);
    out.timestamps_ns = column<int64_t>(value, "timestamps_ns");
    const auto data = value.attr("values");
    out.values.timestamp_ns = data.attr("timestamp_ns").cast<std::optional<int64_t>>();
    out.values.group_ids = column<int64_t>(data, "group_ids", {}, false);
    out.values.element_offsets = column<int64_t>(data, "element_offsets", {}, false);
    out.values.element_colors = column<int64_t>(data, "element_colors");
    out.values.element_shapes = column<int64_t>(data, "element_shapes");
    out.values.element_statuses = column<int64_t>(data, "element_statuses");
    out.values.element_confidences = column<double>(data, "element_confidences");
    out.values.element_timestamps_ns = column<int64_t>(data, "element_timestamps_ns");
    return out;
  }

  t4scene::RouteSequence routes(const py::handle & value) const
  {
    t4scene::RouteSequence out;
    out.indices = required_column<int64_t>(value, "indices", {}, false);
    for (const auto row : value.attr("rows")) {
      auto & route = out.rows.emplace_back();
      route.timestamp_ns = row.attr("timestamp_ns").cast<std::optional<int64_t>>();
      for (const auto segment : row.attr("segments")) {
        auto & converted = route.segments.emplace_back();
        converted.lane_ids = segment.attr("lane_ids").cast<std::vector<int64_t>>();
        converted.preferred_lane_id =
          segment.attr("preferred_lane_id").cast<std::optional<int64_t>>();
      }
    }
    return out;
  }

  t4scene::MapData map(const py::handle & value) const
  {
    t4scene::MapData out;
    out.map_id = value.attr("map_id").cast<std::optional<std::string>>();
    const auto scope = value.attr("scope").cast<std::string>();
    if (scope == "full") {
      out.scope = t4scene::MapScope::Full;
    } else if (scope == "local") {
      out.scope = t4scene::MapScope::Local;
    }
    const auto elevation = value.attr("has_elevation");
    if (!py::isinstance<py::bool_>(elevation)) {
      throw UseSceneCodec{};
    }
    out.has_elevation = elevation.cast<bool>();
    out.global_origin_3d = registration(value);
    const auto planar = value.attr("global_origin");
    if (!planar.is_none()) {
      // The SDK canonicalizes a planar-only registration through a unit heading.
      if (!out.global_origin_3d || py::isinstance(planar, masked_array_)) {
        throw UseSceneCodec{};
      }
      const auto array = contiguous<double>(planar);
      if (array.ndim() != 1 || array.shape(0) != 3) {
        throw UseSceneCodec{};
      }
      auto & origin = out.global_origin.emplace();
      std::memcpy(origin.data(), array.data(), origin.size() * sizeof(double));
    }
    return out;
  }

  py::object masked_array_;
};
}  // namespace diffusion_planner::adapter

#endif  // DIFFUSION_PLANNER_ADAPTER__PYTHON_SCENE_HPP_
