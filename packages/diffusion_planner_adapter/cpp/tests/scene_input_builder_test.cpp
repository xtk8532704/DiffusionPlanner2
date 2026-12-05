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

#include "diffusion_planner_adapter/scene_input_builder.hpp"

#include "diffusion_planner_adapter/dimensions.hpp"

#include <Eigen/Geometry>

#include <gtest/gtest.h>
#include <lanelet2_core/primitives/BasicRegulatoryElements.h>
#include <lanelet2_core/primitives/Polygon.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace diffusion_planner::adapter
{
namespace
{
constexpr size_t current_index = INPUT_T;
constexpr size_t sample_count = INPUT_T_WITH_CURRENT + OUTPUT_T;
constexpr int64_t sample_interval_ns = 100'000'000;
constexpr t4scene::Transform3D identity{1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                                        0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0};

std::shared_ptr<lanelet::LaneletMap> make_map()
{
  const auto boundary = [](const double y) {
    return lanelet::LineString3d(
      lanelet::utils::getId(), {lanelet::Point3d(lanelet::utils::getId(), 0.0, y, 0.0),
                                lanelet::Point3d(lanelet::utils::getId(), 30.0, y, 0.0)});
  };
  auto lane = lanelet::Lanelet(lanelet::utils::getId(), boundary(2.0), boundary(-2.0));
  lane.setAttribute("subtype", "road");
  auto map = std::make_shared<lanelet::LaneletMap>();
  map->add(lane);
  return map;
}

t4scene::T4Scene make_scene(const std::shared_ptr<lanelet::LaneletMap> & map)
{
  t4scene::T4Scene scene;
  scene.current_index = current_index;
  scene.timestamps_ns = t4scene::Array<int64_t>({sample_count});
  scene.ego.emplace();
  scene.ego->shape.emplace();
  scene.ego->shape->length = 4.5;
  scene.ego->shape->width = 2.0;
  scene.ego->shape->base_link_to_front = 3.5;
  scene.ego->shape->wheel_base = 2.8;
  scene.ego->poses_3d.emplace(std::vector<uint64_t>{sample_count, 4, 4});
  scene.ego->velocities_3d.emplace(std::vector<uint64_t>{sample_count, 3});
  scene.ego->angular_velocities_3d.emplace(std::vector<uint64_t>{sample_count, 3});
  scene.ego->tire_steering_angles.emplace(std::vector<uint64_t>{sample_count});
  scene.ego->turn_indicators.emplace(std::vector<uint64_t>{sample_count});
  scene.goal_poses_3d.emplace(std::vector<uint64_t>{sample_count, 4, 4});
  scene.map.emplace();
  scene.map->lanelet_map = map;
  scene.map->scope = t4scene::MapScope::Full;
  scene.map->has_elevation = true;
  scene.map->global_origin_3d = identity;
  scene.global_origin_3d = identity;

  const auto lane_id = map->laneletLayer.begin()->id();
  scene.routes.emplace();
  scene.routes->rows.push_back(t4scene::RouteData{{t4scene::RouteSegment{{lane_id}, lane_id}}});
  scene.routes->indices = t4scene::Array<int64_t>({sample_count});

  for (size_t row = 0; row < sample_count; ++row) {
    scene.timestamps_ns.set(row, static_cast<int64_t>(row + 1) * sample_interval_ns);
    for (size_t i = 0; i < 4; ++i) {
      scene.ego->poses_3d->set(row * 16 + i * 5, 1.0);
      scene.goal_poses_3d->set(row * 16 + i * 5, 1.0);
    }
    scene.ego->poses_3d->set(row * 16 + 3, 1.0);
    scene.ego->velocities_3d->set(row * 3, 2.0);
    scene.ego->tire_steering_angles->set(row, 0.05);
    scene.goal_poses_3d->set(row * 16 + 3, 20.0);
  }
  scene.validate();
  return scene;
}
}  // namespace

TEST(SceneInputBuilder, UsesDecisionAnchorAndPreferredRoute)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  scene.map->global_origin_3d.reset();
  scene.map->global_origin = t4scene::Pose2D{100.0, 0.0, 0.0};
  scene.global_origin_3d = t4scene::Transform3D{1.0, 0.0, 0.0, 104.0, 0.0, 1.0, 0.0, 0.0,
                                                0.0, 0.0, 1.0, 0.0,   0.0, 0.0, 0.0, 1.0};

  // A subsequent ego pose can be far from the current decision pose.
  scene.ego->poses_3d->set((current_index + 1) * 16 + 3, 1000.0);

  const auto result = build_scene_input(scene, *context);
  ASSERT_TRUE(result.has_value()) << result.error();
  EXPECT_DOUBLE_EQ(result->ego_to_map(0, 3), 5.0);
  EXPECT_FLOAT_EQ(result->tensors.at("goal_pose")(0), 19.0);
  const auto & route = result->tensors.at("route_waypoints");
  EXPECT_FLOAT_EQ(route(0, 0), 0.0);
  EXPECT_FLOAT_EQ(route(1, 0), 5.0);
  EXPECT_FLOAT_EQ(route(1, 2), 1.0);
  EXPECT_EQ(result->tensors.count("initial_noise"), 0U);
}

TEST(SceneInputBuilder, ProjectsPlanarMapUsingOnlyEgoPositionAndHeadingInXY)
{
  const auto map = make_map();
  const auto point = [](double x, double y) {
    return lanelet::Point3d(lanelet::utils::getId(), x, y, 0.0);
  };
  lanelet::LineString3d border(lanelet::utils::getId(), {point(0.0, 3.0), point(30.0, 3.0)});
  border.setAttribute("type", "road_border");
  map->add(border);
  lanelet::LineString3d stop(lanelet::utils::getId(), {point(5.0, -2.0), point(5.0, 2.0)});
  stop.setAttribute("type", "stop_line");
  map->add(stop);
  lanelet::Polygon3d intersection(
    lanelet::utils::getId(), {point(5.0, -3.0), point(5.0, 3.0), point(9.0, 0.0)});
  intersection.setAttribute("type", "intersection_area");
  map->add(intersection);
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  scene.map->has_elevation = false;
  const auto level = build_scene_input(scene, *context);
  ASSERT_TRUE(level.has_value()) << level.error();

  const Eigen::Isometry3d anchor = Eigen::Translation3d(1.0, 0.0, 25.0) *
                                   Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitY()) *
                                   Eigen::AngleAxisd(0.1, Eigen::Vector3d::UnitX());
  for (size_t row = 0; row < 4; ++row) {
    for (size_t column = 0; column < 4; ++column) {
      scene.ego->poses_3d->set(current_index * 16 + row * 4 + column, anchor.matrix()(row, column));
    }
  }
  const auto tilted = build_scene_input(scene, *context);
  ASSERT_TRUE(tilted.has_value()) << tilted.error();
  EXPECT_DOUBLE_EQ(tilted->ego_to_map(2, 3), 25.0);
  EXPECT_EQ(tilted->tensors.at("route_waypoints"), level->tensors.at("route_waypoints"));

  scene.map->has_elevation = true;
  const auto elevated = build_scene_input(scene, *context);
  ASSERT_TRUE(elevated.has_value()) << elevated.error();
  for (const auto * key : {"lanes", "road_borders", "stop_lines", "intersection_area"}) {
    const auto & reference = level->tensors.at(key);
    const xt::xarray<float> zeros = xt::zeros<float>(reference.shape());
    EXPECT_NE(reference, zeros) << key;
    EXPECT_EQ(tilted->tensors.at(key), reference) << key;
    EXPECT_EQ(elevated->tensors.at(key), zeros) << key;
  }
}

TEST(SceneInputBuilder, RecordedSignalsDoNotReadFutureEgo)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  EXPECT_FALSE(build_scene_input(scene, *context, TrafficLightFuture::Recorded).has_value());
  scene.traffic_lights.emplace();
  scene.traffic_lights->available = t4scene::Array<bool>({sample_count});
  scene.traffic_lights->group_offsets = t4scene::Array<int64_t>({sample_count + 1});
  scene.validate();
  const auto baseline = build_scene_input(scene, *context, TrafficLightFuture::Recorded);
  ASSERT_TRUE(baseline.has_value()) << baseline.error();
  for (size_t row = current_index + 1; row < sample_count; ++row) {
    scene.ego->poses_3d->set(row * 16 + 3, -900.0);
    scene.ego->velocities_3d->set(row * 3, 70.0);
    scene.ego->tire_steering_angles->set(row, -0.8);
    scene.goal_poses_3d->set(row * 16 + 3, -250.0);
  }
  const auto changed = build_scene_input(scene, *context, TrafficLightFuture::Recorded);
  ASSERT_TRUE(changed.has_value()) << changed.error();
  EXPECT_EQ(baseline->tensors, changed->tensors);
}

TEST(SceneInputBuilder, HazardIndicatorsPreserveTheWindow)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  scene.traffic_lights.emplace();
  scene.traffic_lights->available = t4scene::Array<bool>({sample_count});
  scene.traffic_lights->group_offsets = t4scene::Array<int64_t>({sample_count + 1});
  scene.ego->turn_indicators->set(current_index - 2, 2);
  scene.ego->turn_indicators->set(current_index - 1, 4);
  scene.ego->turn_indicators->set(current_index, 4);
  scene.ego->turn_indicators->set(current_index + 1, 4);
  scene.ego->turn_indicators->set(current_index + 2, 3);
  scene.validate();

  const auto online = build_scene_input(scene, *context);
  ASSERT_TRUE(online.has_value()) << online.error();
  const auto & history = online->tensors.at("turn_indicators");
  EXPECT_FLOAT_EQ(history(INPUT_T - 2), 2.0F);
  EXPECT_FLOAT_EQ(history(INPUT_T - 1), 0.0F);
  EXPECT_FLOAT_EQ(history(INPUT_T), 0.0F);

  const auto training = build_training_sample(scene, *context);
  ASSERT_TRUE(training.has_value()) << training.error();
  EXPECT_EQ(training->tensors.at("turn_indicators"), history);
  EXPECT_FLOAT_EQ(training->tensors.at("turn_indicators_future")(0), 0.0F);
  EXPECT_FLOAT_EQ(training->tensors.at("turn_indicators_future")(1), 3.0F);

  scene.ego->turn_indicators->set(current_index, 5);
  const auto invalid = build_scene_input(scene, *context);
  ASSERT_FALSE(invalid.has_value());
  EXPECT_EQ(invalid.error(), "invalid T4Scene turn indicator");
}

TEST(SceneInputBuilder, RecordedSignalsRetainObservationAcrossAnchor)
{
  const auto map = make_map();
  const auto lane_id = map->laneletLayer.begin()->id();
  auto lane = map->laneletLayer.get(lane_id);
  const auto light_id = lanelet::utils::getId();
  const auto light = lanelet::TrafficLight::make(light_id, {}, {lane.leftBound()});
  lane.addRegulatoryElement(light);
  map->add(light);
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  auto & sequence = scene.traffic_lights.emplace();
  sequence.available = t4scene::Array<bool>({sample_count});
  sequence.timestamps_ns.emplace(std::vector<uint64_t>{sample_count});
  const auto report_stamp = scene.timestamps_ns.at(current_index - 1);
  sequence.group_offsets = t4scene::Array<int64_t>({sample_count + 1});
  for (auto row = current_index - 1; row <= current_index + 1; ++row) {
    sequence.available.set(row, true);
    sequence.timestamps_ns->set(row, report_stamp);
    sequence.group_offsets.set(row + 1, row - current_index + 2);
  }
  for (auto row = current_index + 3; row <= sample_count; ++row) {
    sequence.group_offsets.set(row, 3);
  }
  sequence.values.group_ids =
    t4scene::Array<int64_t>::from_values({light_id, light_id, light_id}, {3});
  sequence.values.element_offsets = t4scene::Array<int64_t>::from_values({0, 1, 2, 3}, {4});
  sequence.values.element_colors = t4scene::Array<int64_t>::from_values({1, 1, 1}, {3});
  scene.validate();

  const auto result = build_scene_input(scene, *context, TrafficLightFuture::Recorded);
  ASSERT_TRUE(result.has_value()) << result.error();
  const auto & future = result->tensors.at("lane_traffic_light_future");
  EXPECT_FLOAT_EQ(future(0, 0, 2), 1.0F);
  EXPECT_FLOAT_EQ(future(0, 1, 3), 1.0F);
}

TEST(SceneInputBuilder, UsesGroupTimeAndKeepsLateSignalCorrectionOutOfInputs)
{
  const auto map = make_map();
  auto lane = map->laneletLayer.get(map->laneletLayer.begin()->id());
  const auto light_id = lanelet::utils::getId();
  const auto light = lanelet::TrafficLight::make(light_id, {}, {lane.leftBound()});
  lane.addRegulatoryElement(light);
  map->add(light);
  const auto other_id = lanelet::utils::getId();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  auto & sequence = scene.traffic_lights.emplace();
  sequence.available = t4scene::Array<bool>({sample_count});
  sequence.timestamps_ns.emplace(std::vector<uint64_t>{sample_count});
  const auto group_stamp = scene.timestamps_ns.at(current_index - 1);
  const auto batch_stamp = scene.timestamps_ns.at(current_index);
  for (auto row = current_index - 1; row <= current_index + 2; ++row) {
    sequence.available.set(row, true);
    sequence.timestamps_ns->set(row, row < current_index ? group_stamp : batch_stamp);
  }
  sequence.group_offsets = t4scene::Array<int64_t>({sample_count + 1});
  sequence.group_offsets.set(current_index, 1);
  sequence.group_offsets.set(current_index + 1, 3);
  sequence.group_offsets.set(current_index + 2, 5);
  for (auto row = current_index + 3; row <= sample_count; ++row) {
    sequence.group_offsets.set(row, 6);
  }
  sequence.values.group_ids = t4scene::Array<int64_t>::from_values(
    {light_id, other_id, light_id, other_id, light_id, other_id}, {6});
  sequence.values.element_offsets =
    t4scene::Array<int64_t>::from_values({0, 1, 2, 3, 4, 5, 6}, {7});
  sequence.values.element_colors = t4scene::Array<int64_t>::from_values({1, 3, 1, 3, 3, 3}, {6});
  sequence.values.element_timestamps_ns = t4scene::Array<int64_t>::from_values(
    {group_stamp, batch_stamp, group_stamp, batch_stamp, group_stamp, batch_stamp}, {6});
  scene.validate();

  const auto result = build_scene_input(scene, *context, TrafficLightFuture::Recorded, 0.4);
  ASSERT_TRUE(result.has_value()) << result.error();
  const auto & past = result->tensors.at("lane_traffic_light_past");
  const auto & future = result->tensors.at("lane_traffic_light_future");
  EXPECT_FLOAT_EQ(past(0, INPUT_T, 2), 1.0F);  // Red was visible at the decision.
  EXPECT_FLOAT_EQ(future(0, 0, 0), 1.0F);      // Equal-stamped correction visible to targets.
  EXPECT_FLOAT_EQ(future(0, 1, 3), 1.0F);      // A group omitted by the producer stays unknown.
  const auto stricter = build_scene_input(scene, *context, TrafficLightFuture::Recorded, 0.15);
  ASSERT_TRUE(stricter.has_value()) << stricter.error();
  EXPECT_FLOAT_EQ(stricter->tensors.at("lane_traffic_light_future")(0, 0, 3), 1.0F);
}

TEST(SceneInputBuilder, RequiresCoordinateRegistration)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  scene.map->global_origin_3d.reset();

  EXPECT_FALSE(build_scene_input(scene, *context).has_value());
}

TEST(SceneInputBuilder, PreservesMeasuredCylinderSides)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  auto & sequence = scene.annotations.emplace();
  sequence.available = t4scene::Array<bool>({sample_count});
  sequence.available.set(current_index, true);
  sequence.cylinder_offsets.emplace(std::vector<uint64_t>{sample_count + 1});
  for (size_t row = current_index + 1; row <= sample_count; ++row) {
    sequence.cylinder_offsets->set(row, 1);
  }
  auto & cylinder = sequence.values.cylinders.emplace();
  cylinder.positions = t4scene::Array<double>::from_values({4.0, 0.0, 0.0}, {1, 3});
  cylinder.orientations = t4scene::Array<double>::from_values({0.0, 0.0, 0.0, 1.0}, {1, 4});
  cylinder.labels = t4scene::Array<int64_t>::from_values({7}, {1});
  cylinder.dimensions = t4scene::Array<double>::from_values({0.65, 1.15, 1.75}, {1, 3});
  cylinder.track_ids.emplace(1, std::string{"cylinder"});
  scene.validate();

  const auto result = build_scene_input(scene, *context);
  ASSERT_TRUE(result.has_value()) << result.error();
  EXPECT_EQ(result->selected_track_ids, (std::vector<std::string>{"cylinder"}));
  EXPECT_FLOAT_EQ(result->tensors.at("agent_shape")(0, 0), 0.65F);
  EXPECT_FLOAT_EQ(result->tensors.at("agent_shape")(0, 1), 1.15F);
}

TEST(SceneInputBuilder, ReadsSlicedNeighborPoseColumnsAndMasks)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  auto & sequence = scene.annotations.emplace();
  sequence.available = t4scene::Array<bool>({sample_count});
  sequence.available.set(current_index, true);
  sequence.box_offsets.emplace(std::vector<uint64_t>{sample_count + 1});
  for (size_t row = current_index + 1; row <= sample_count; ++row) {
    sequence.box_offsets->set(row, 3);
  }
  auto & boxes = sequence.values.boxes.emplace();
  auto positions = t4scene::Array<double>::from_values(
    {99.0, 99.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0, 8.0, 2.0, 0.0}, {4, 3});
  positions.set_mask({0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0});
  boxes.positions = positions.slice_rows(1, 3);
  auto orientations = t4scene::Array<double>::from_values(
    {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0}, {4, 4});
  orientations.set_mask({0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0});
  boxes.orientations = orientations.slice_rows(1, 3);
  boxes.labels = t4scene::Array<int64_t>::from_values({2, 2, 2}, {3});
  boxes.dimensions =
    t4scene::Array<double>::from_values({2.0, 4.0, 1.5, 2.0, 4.0, 1.5, 2.0, 4.0, 1.5}, {3, 3});
  boxes.track_ids =
    std::vector<std::optional<std::string>>{"masked_position", "masked_orientation", "visible"};
  scene.validate();

  const auto result = build_scene_input(scene, *context);
  ASSERT_TRUE(result.has_value()) << result.error();
  EXPECT_EQ(result->selected_track_ids, (std::vector<std::string>{"visible"}));
  const auto & history = result->tensors.at("neighbor_agents_past");
  EXPECT_FLOAT_EQ(history(0, current_index, 0), 7.0F);
  EXPECT_FLOAT_EQ(history(0, current_index, 1), 2.0F);
  EXPECT_FLOAT_EQ(history(0, current_index, 2), -1.0F);
}

TEST(SceneInputBuilder, UsesEarlierRowsForThreeSecondNeighborHistoryWithOneSecondMaxAge)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  // This fixture exposes 36 sampled history rows while the tensor starts at row 6.
  constexpr size_t anchor = 36;
  constexpr size_t first_output = anchor - INPUT_T;
  scene.current_index = anchor;
  auto & sequence = scene.annotations.emplace();
  sequence.available = t4scene::Array<bool>({sample_count});
  sequence.available.set(0, true);
  sequence.available.set(anchor, true);
  sequence.timestamps_ns.emplace(std::vector<uint64_t>{sample_count});
  const auto first_time = scene.timestamps_ns.at(first_output);
  sequence.timestamps_ns->set(0, first_time - 1'000'000'000);
  sequence.timestamps_ns->set(anchor, scene.timestamps_ns.at(anchor));
  sequence.box_offsets.emplace(std::vector<uint64_t>{sample_count + 1});
  for (size_t row = 1; row <= sample_count; ++row) {
    sequence.box_offsets->set(row, row <= anchor ? 1 : 2);
  }
  auto & boxes = sequence.values.boxes.emplace();
  boxes.positions = t4scene::Array<double>::from_values({6., 0., 0., 8., 0., 0.}, {2, 3});
  boxes.orientations =
    t4scene::Array<double>::from_values({0., 0., 0., 1., 0., 0., 0., 1.}, {2, 4});
  boxes.labels = t4scene::Array<int64_t>::from_values({2, 2}, {2});
  boxes.dimensions =
    t4scene::Array<double>::from_values({2., 4., 1.5, 2., 4., 1.5}, {2, 3});
  boxes.track_ids = std::vector<std::optional<std::string>>{"car", "car"};

  const auto result = build_scene_input(scene, *context);
  ASSERT_TRUE(result.has_value()) << result.error();
  const auto & history = result->tensors.at("neighbor_agents_past");
  ASSERT_EQ(history.shape()[1], 31U);
  EXPECT_FLOAT_EQ(history(0, 0, 0), 5.F);  // Exact age of 1.0 s is allowed.
  EXPECT_FLOAT_EQ(history(0, 1, 0), 0.F);  // The same pose is stale 0.1 s later.
  EXPECT_FLOAT_EQ(history(0, 30, 0), 7.F);
}

TEST(SceneInputBuilder, TrainingTargetsFollowAnchorTrackRowsAndNeverUsePastObservations)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  scene.traffic_lights.emplace();
  scene.traffic_lights->available = t4scene::Array<bool>({sample_count});
  scene.traffic_lights->group_offsets = t4scene::Array<int64_t>({sample_count + 1});
  scene.ego->poses_3d->set((current_index + 1) * 16 + 3, 3.0);
  scene.ego->turn_indicators->set(current_index + 1, 2);
  auto & annotations = scene.annotations.emplace();
  annotations.available = t4scene::Array<bool>({sample_count});
  annotations.available.set(current_index, true);
  annotations.available.set(current_index + 2, true);
  annotations.box_offsets.emplace(std::vector<uint64_t>{sample_count + 1});
  for (size_t row = current_index + 1; row <= sample_count; ++row) {
    annotations.box_offsets->set(row, row <= current_index + 2 ? 1 : 3);
  }
  auto & boxes = annotations.values.boxes.emplace();
  boxes.positions =
    t4scene::Array<double>::from_values({4.0, 0.0, 0.0, 0.1, 0.0, 0.0, 6.0, 0.0, 0.0}, {3, 3});
  boxes.orientations = t4scene::Array<double>::from_values(
    {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {3, 4});
  boxes.labels = t4scene::Array<int64_t>::from_values({2, 2, 2}, {3});
  boxes.dimensions =
    t4scene::Array<double>::from_values({2.0, 4.0, 1.5, 2.0, 4.0, 1.5, 2.0, 4.0, 1.5}, {3, 3});
  boxes.track_ids = std::vector<std::optional<std::string>>{"selected", "new", "selected"};
  scene.validate();

  const auto result = build_training_sample(scene, *context, 0.2, 0.15);
  ASSERT_TRUE(result.has_value()) << result.error();
  EXPECT_EQ(result->tensors.size(), 19U);
  EXPECT_EQ(result->selected_track_ids, (std::vector<std::string>{"selected"}));
  EXPECT_FLOAT_EQ(result->tensors.at("ego_agent_future")(0, 0), 2.0F);
  EXPECT_FLOAT_EQ(result->tensors.at("turn_indicators_future")(0), 2.0F);
  const auto & future = result->tensors.at("neighbor_agents_future");
  EXPECT_FLOAT_EQ(future(0, 0, 2), 0.0F);
  EXPECT_FLOAT_EQ(future(0, 1, 0), 5.0F);
  EXPECT_FLOAT_EQ(future(0, 2, 0), 5.0F);
  EXPECT_FLOAT_EQ(future(0, 3, 2), 0.0F);

  scene.ego->odometry_timestamps_ns = scene.timestamps_ns.clone();
  scene.ego->odometry_timestamps_ns->set(
    sample_count - 1, scene.timestamps_ns.at(sample_count - 2));
  EXPECT_FALSE(build_training_sample(scene, *context).has_value());
  EXPECT_TRUE(build_scene_input(scene, *context, TrafficLightFuture::Recorded).has_value());
}

}  // namespace diffusion_planner::adapter
