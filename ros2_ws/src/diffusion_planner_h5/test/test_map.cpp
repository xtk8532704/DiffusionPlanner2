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

#include "../src/map.hpp"

#include <gtest/gtest.h>
#include <lanelet2_core/LaneletMap.h>
#include <lanelet2_core/primitives/BoundingBox.h>

#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace diffusion_planner::h5
{
namespace
{
class RecordedMapTest : public testing::Test
{
protected:
  void SetUp() override
  {
    auto pattern = (std::filesystem::temp_directory_path() / "dp2-h5-map-XXXXXX").string();
    ASSERT_NE(mkdtemp(pattern.data()), nullptr);
    directory_ = pattern;
  }

  void TearDown() override { std::filesystem::remove_all(directory_); }

  void write_point(double latitude = 35.01, double longitude = 139.01, bool elevation = true)
  {
    std::ofstream(directory_ / "lanelet2_map.osm")
      << "<osm version=\"0.6\"><node id=\"1\" lat=\"" << latitude << "\" lon=\"" << longitude
      << "\">" << (elevation ? "<tag k=\"ele\" v=\"20\"/>" : "")
      << "<tag k=\"local_x\" v=\"3\"/><tag k=\"local_y\" v=\"4\"/></node></osm>";
  }

  void check_point(const std::array<double, 3> & expected)
  {
    const auto map = load_map(directory_ / "lanelet2_map.osm");
    const auto & layer = map.lanelet_map->pointLayer;
    const auto point = layer.get(1);
    EXPECT_NEAR(point.x(), expected[0], 1e-6);
    EXPECT_NEAR(point.y(), expected[1], 1e-6);
    EXPECT_NEAR(point.z(), expected[2], 1e-6);
    const lanelet::BoundingBox2d bounds(
      lanelet::BasicPoint2d(expected[0] - 0.001, expected[1] - 0.001),
      lanelet::BasicPoint2d(expected[0] + 0.001, expected[1] + 0.001));
    const auto found = layer.search(bounds);
    ASSERT_EQ(found.size(), 1U);
    EXPECT_EQ(found.front().id(), 1);
  }

  std::filesystem::path directory_;
};

TEST_F(RecordedMapTest, ConfiguredProjectorsKeepExistingCoordinates)
{
  write_point();
  struct Example
  {
    const char * kind;
    double scale;
    std::array<double, 3> point;
  };
  const std::array examples{
    Example{"LocalCartesianUTM", 0.9996, {934.81583157, 1090.95786817, 20.0}},
    Example{"LocalCartesian", 0.9996, {912.77347656, 1109.45583362, 19.83793652}},
    Example{"TransverseMercator", 0.9996, {912.40550934, 1109.00857138, 20.0}},
    Example{"TransverseMercator", 0.5, {456.38531188, 554.72617992, 20.0}},
    Example{"local", 0.9996, {3.0, 4.0, 20.0}},
  };
  for (const auto & example : examples) {
    SCOPED_TRACE(example.kind);
    std::ofstream(directory_ / "map_projector_info.yaml")
      << "projector_type: " << example.kind << "\nscale_factor: " << example.scale
      << "\nmap_origin: {latitude: 35.0, longitude: 139.0, altitude: 50.0}\n";
    check_point(example.point);
  }
}

TEST_F(RecordedMapTest, InfersProjectionAndPreservesMissingElevation)
{
  write_point();
  check_point({18418.72221612, 75961.59259897, 20.0});
  EXPECT_TRUE(load_map(directory_ / "lanelet2_map.osm").has_elevation.value());
  write_point(0.0, 0.0, false);
  check_point({3.0, 4.0, 0.0});
  EXPECT_FALSE(load_map(directory_ / "lanelet2_map.osm").has_elevation.value());
}
}  // namespace
}  // namespace diffusion_planner::h5
