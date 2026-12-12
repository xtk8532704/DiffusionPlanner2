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

#include "map.hpp"

#include <diffusion_planner_adapter/scene_input_builder.hpp>
#include <t4scene_generation/generator.hpp>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <array>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace py = pybind11;
namespace dp = diffusion_planner::adapter;
namespace h5 = diffusion_planner::h5;
namespace generation = t4scene::ros2::generation;

class RecordedMap {
public:
  explicit RecordedMap(const std::filesystem::path &path)
      : map_(h5::load_map(path)),
        context_(dp::build_map_context(map_.lanelet_map)) {}

  const t4scene::MapData &map() const { return map_; }
  const dp::LaneSegmentContext &context() const { return *context_; }

private:
  t4scene::MapData map_;
  std::unique_ptr<dp::LaneSegmentContext> context_;
};

size_t annotation_count(const std::optional<t4scene::Array<int64_t>> &offsets,
                        size_t row) {
  return offsets ? offsets->at(row + 1) - offsets->at(row) : 0;
}

class RecordedBag {
public:
  RecordedBag(const std::filesystem::path &bag,
              const std::filesystem::path &profile,
              const generation::BoxExpansion &expansion,
              const std::array<double, 4> &vehicle)
      : source_(generation::open_bag(bag, profile, expansion)),
        shape_{vehicle[0], vehicle[1], vehicle[2], vehicle[3], 0.0} {}

  const generation::SceneBuilder &source() const { return *source_; }

  py::object frame(int64_t anchor, const RecordedMap &map,
                   const dp::BuilderParam param) const {
    auto frame = [&] {
      const py::gil_scoped_release release;
      auto recorded = source_->build_recorded_window_with_route(anchor, {"h5"});
      if (!recorded.active_route) {
        return std::optional<Frame>{};
      }
      auto &scene = recorded.scene;
      scene.map = map.map();
      scene.global_origin_3d = h5::identity;
      scene.ego->shape = shape_;
      auto sample = dp::build_training_sample(scene, map.context(), param);
      if (!sample) {
        throw std::invalid_argument(sample.error());
      }
      const auto current = scene.current_index;
      const auto &ego = *scene.ego;
      const auto &pose = sample->ego_to_map;
      const Eigen::Map<const Eigen::Vector3d> velocity(
          ego.velocities_3d->data() + 3 * current);
      const Eigen::Map<const Eigen::Vector3d> angular_velocity(
          ego.angular_velocities_3d->data() + 3 * current);
      size_t objects = 0;
      if (scene.annotations && scene.annotations->available.at(current)) {
        const auto &annotations = *scene.annotations;
        objects = annotation_count(annotations.box_offsets, current) +
                  annotation_count(annotations.cylinder_offsets, current) +
                  annotation_count(annotations.polygon_offsets, current);
      }
      return std::optional<Frame>{Frame{
          std::move(sample->tensors), pose,
          static_cast<float>(velocity.dot(pose.topLeftCorner<3, 3>().col(0))),
          static_cast<float>(
              angular_velocity.dot(pose.topLeftCorner<3, 3>().col(2))),
          static_cast<uint8_t>(ego.turn_indicators->at(current)),
          static_cast<int32_t>(objects)}};
    }();
    if (!frame) {
      return py::none();
    }

    py::dict tensors;
    for (auto &[name, tensor] : frame->tensors) {
      const std::vector<py::ssize_t> shape(tensor.shape().begin(),
                                           tensor.shape().end());
      auto storage = std::make_unique<xt::xarray<float>>(std::move(tensor));
      py::capsule owner(storage.get(), [](void *data) {
        delete static_cast<xt::xarray<float> *>(data);
      });
      auto *data = storage.release()->data();
      tensors[py::str(name)] = py::array_t<float>(shape, data, owner);
    }
    py::array_t<double> pose({py::ssize_t{4}, py::ssize_t{4}});
    auto matrix = pose.mutable_unchecked<2>();
    for (Eigen::Index row = 0; row < 4; ++row) {
      for (Eigen::Index col = 0; col < 4; ++col) {
        matrix(row, col) = frame->ego_to_map(row, col);
      }
    }
    return py::make_tuple(std::move(tensors), std::move(pose), frame->speed,
                          frame->yaw_rate, frame->turn_indicator,
                          frame->num_objects);
  }

private:
  struct Frame {
    dp::TensorMap tensors;
    Eigen::Matrix4d ego_to_map;
    float speed;
    float yaw_rate;
    uint8_t turn_indicator;
    int32_t num_objects;
  };

  std::unique_ptr<generation::SceneBuilder> source_;
  t4scene::EgoShape shape_;
};
} // namespace

PYBIND11_MODULE(diffusion_planner_h5, module) {
  py::class_<RecordedMap>(module, "RecordedMap")
      .def(py::init<const std::filesystem::path &>(),
           py::call_guard<py::gil_scoped_release>());
  py::class_<RecordedBag>(module, "RecordedBag")
      .def(
          py::init<const std::filesystem::path &, const std::filesystem::path &,
                   const generation::BoxExpansion &,
                   const std::array<double, 4> &>(),
          py::call_guard<py::gil_scoped_release>())
      .def("observation_timestamps_ns",
           [](const RecordedBag &bag, const std::string &component) {
             return bag.source().observation_timestamps_ns(component);
           })
      .def("odometry_positions",
           [](const RecordedBag &bag) {
             return bag.source().odometry_positions();
           })
      .def("window_anchors",
           [](const RecordedBag &bag, int64_t interval_ns) {
             return bag.source().window_anchors(interval_ns);
           })
      .def("topic",
           [](const RecordedBag &bag, const std::string &component) {
             return bag.source().topic(component);
           })
      .def("frame", &RecordedBag::frame);
}
