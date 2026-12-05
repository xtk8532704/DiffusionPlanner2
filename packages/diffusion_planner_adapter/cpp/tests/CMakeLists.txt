cmake_minimum_required(VERSION 3.17)
project(diffusion_planner_adapter_tests LANGUAGES CXX)

enable_testing()
if(NOT TARGET diffusion_planner::adapter)
  find_package(diffusion_planner_adapter CONFIG REQUIRED)
endif()
find_package(GTest CONFIG REQUIRED)
add_executable(test_diffusion_planner_adapter
  lane_segment_split_test.cpp
  lanelet_edge_case_test.cpp
  lanelet_test.cpp
  map_level_selection_test.cpp
  road_border_split_test.cpp
  route_segment_selection_test.cpp
  route_waypoints_test.cpp
  scene_input_builder_test.cpp
)
target_link_libraries(test_diffusion_planner_adapter PRIVATE diffusion_planner::adapter GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(test_diffusion_planner_adapter)
