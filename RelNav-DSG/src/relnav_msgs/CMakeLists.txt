cmake_minimum_required(VERSION 3.16)
project(relnav_msgs)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/SemanticGoalConstraint.msg"
  "msg/TraversabilityGrid.msg"
  "msg/FollowTrajectory.msg"
  "srv/BindFollowTarget.srv"
  "srv/FollowEvent.srv"
  "srv/PatrolOperation.srv"
  "msg/TopoRoute.msg"
  "msg/ExecutionStatus.msg"
  "msg/LocalizationStatus.msg"
  "msg/TerrainStatus.msg"
  "msg/KeyframeInfo.msg"
  DEPENDENCIES builtin_interfaces std_msgs geometry_msgs
)

# Install shared header-only sensor contracts alongside generated C++ messages.
install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
ament_export_dependencies(rosidl_default_runtime std_msgs geometry_msgs)
ament_package()
