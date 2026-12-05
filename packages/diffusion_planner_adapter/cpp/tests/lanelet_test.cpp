// Copyright 2025 TIER IV, Inc.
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

#include "lanelet_test.hpp"

#include "diffusion_planner_adapter/dimensions.hpp"
#include "diffusion_planner_adapter/scene_input_builder.hpp"

#include <stdexcept>

namespace diffusion_planner::adapter::test
{

TEST(MapContext, RejectsMissingGeometry)
{
  EXPECT_THROW(build_map_context(nullptr), std::invalid_argument);
}

TEST_F(LaneletTest, ZeroCapacityReturnsNoLaneOrRouteSegments)
{
  const auto context = build_map_context(lanelet_map_);
  const auto identity = Eigen::Matrix4d::Identity();
  EXPECT_TRUE(context->select_lane_segment_indices(identity, 0).empty());
  EXPECT_TRUE(context->select_route_segment_indices({lanelet_.id()}, identity, 0, 0, 0, 0).empty());
  const auto [lanes, types, limits] = context->create_tensor_data_from_indices(identity, {}, 0);
  EXPECT_EQ(lanes.size(), 0U);
  EXPECT_EQ(types.size(), 0U);
  EXPECT_EQ(limits.size(), 0U);
}

TEST_F(LaneletTest, RejectsNegativeCountsAndUnknownSegmentIndices)
{
  const auto context = build_map_context(lanelet_map_);
  const auto identity = Eigen::Matrix4d::Identity();
  EXPECT_THROW(context->select_lane_segment_indices(identity, -1), std::invalid_argument);
  EXPECT_THROW(
    context->select_route_segment_indices({}, identity, 0, 0, 0, -1), std::invalid_argument);
  EXPECT_THROW(context->create_tensor_data_from_indices(identity, {}, -1), std::invalid_argument);
  EXPECT_THROW(context->create_route_waypoint_tensor(identity, {}, -1, 1.0), std::invalid_argument);
  EXPECT_THROW(context->get_traffic_light_ids({-1}), std::out_of_range);
  EXPECT_THROW(context->create_tensor_data_from_indices(identity, {1}, 1), std::out_of_range);
  EXPECT_THROW(context->create_route_waypoint_tensor(identity, {1}, 1, 1.0), std::out_of_range);
}

TEST_F(LaneletTest, ConvertToLaneSegments)
{
  auto lane_segments = convert_to_internal_lanelet_map(lanelet_map_);

  EXPECT_EQ(lane_segments.lane_segments.size(), 1);  // Expect one lanelet to be converted
  EXPECT_EQ(lane_segments.lane_segments[0].centerline.size(), POINTS_PER_SEGMENT);
}

}  // namespace diffusion_planner::adapter::test
