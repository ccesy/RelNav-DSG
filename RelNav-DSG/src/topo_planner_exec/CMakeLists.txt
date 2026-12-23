cmake_minimum_required(VERSION 3.16)
project(topo_planner_exec LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(action_msgs REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(nav2_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(hydra_msgs REQUIRED)
find_package(relnav_msgs REQUIRED)
find_package(spark_dsg REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(nlohmann_json REQUIRED)

# Pure Algorithm Core Library (strictly decoupled from rclcpp::Node)
add_library(places_astar_core SHARED
  src/places_astar.cpp
)
target_include_directories(places_astar_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(places_astar_core PUBLIC
  spark_dsg::spark_dsg
  Eigen3::Eigen
)

# ROS 2 ComposableNodes Library
add_library(topo_planner_components SHARED
  src/topo_planner_node.cpp
  src/nav2_goal_bridge_node.cpp
)
target_include_directories(topo_planner_components PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(topo_planner_components PUBLIC
  places_astar_core
  nlohmann_json::nlohmann_json
)
ament_target_dependencies(topo_planner_components PUBLIC
  rclcpp
  rclcpp_action
  action_msgs
  rclcpp_components
  geometry_msgs
  nav_msgs
  std_msgs
  nav2_msgs
  tf2
  tf2_ros
  tf2_eigen
  hydra_msgs
  relnav_msgs
)

rclcpp_components_register_node(topo_planner_components
  PLUGIN "topo_planner_exec::TopoPlannerNode"
  EXECUTABLE topo_planner_node
)
rclcpp_components_register_node(topo_planner_components
  PLUGIN "topo_planner_exec::Nav2GoalBridgeNode"
  EXECUTABLE nav2_goal_bridge_node
)

install(TARGETS places_astar_core topo_planner_components
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/
  DESTINATION include
)

if(BUILD_TESTING)
  enable_testing()
  add_executable(place_anchor_test test/place_anchor_test.cpp)
  target_link_libraries(place_anchor_test PRIVATE places_astar_core)
  add_test(NAME place_anchor COMMAND place_anchor_test)
endif()

ament_export_include_directories(include)
ament_export_libraries(places_astar_core)
ament_package()
