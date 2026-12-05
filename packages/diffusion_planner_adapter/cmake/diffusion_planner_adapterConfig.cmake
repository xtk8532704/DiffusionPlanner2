include(CMakeFindDependencyMacro)
find_dependency(Eigen3)
# Load xtensor before the Lanelet2 package adds its legacy CMake find modules.
find_dependency(xtensor)
find_dependency(lanelet2_core)
find_dependency(t4scene CONFIG)
find_dependency(tl-expected CONFIG)
include("${CMAKE_CURRENT_LIST_DIR}/diffusion_planner_targets.cmake")
