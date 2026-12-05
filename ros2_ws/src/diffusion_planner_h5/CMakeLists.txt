cmake_minimum_required(VERSION 3.17)
project(diffusion_planner_h5 LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(diffusion_planner_adapter REQUIRED)
find_package(autoware_lanelet2_extension REQUIRED)
find_package(t4scene_generation REQUIRED)
find_package(lanelet2_io REQUIRED)
find_package(lanelet2_projection REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(pugixml CONFIG REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 CONFIG REQUIRED)

add_library(recorded_map STATIC src/map.cpp)
set_target_properties(recorded_map PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(recorded_map PUBLIC t4scene::data yaml-cpp pugixml::pugixml)
ament_target_dependencies(recorded_map PUBLIC
  autoware_lanelet2_extension lanelet2_io lanelet2_projection)

pybind11_add_module(diffusion_planner_h5 MODULE NO_EXTRAS src/recorded.cpp)
target_link_libraries(diffusion_planner_h5 PRIVATE
  diffusion_planner::adapter t4scene::ros2::generation recorded_map)

ament_get_python_install_dir(python_install_dir)
install(TARGETS diffusion_planner_h5 LIBRARY DESTINATION "${python_install_dir}")
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_recorded_map test/test_map.cpp)
  target_link_libraries(test_recorded_map recorded_map)
endif()

ament_package()
