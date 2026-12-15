cmake_minimum_required(VERSION 3.16)
project(dsg_reasoner_bridge LANGUAGES CXX)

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
find_package(hydra REQUIRED)
find_package(std_srvs REQUIRED)
find_package(OpenCV 4 REQUIRED)
find_package(DBoW2 REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(message_filters REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(hydra_msgs REQUIRED)
find_package(pose_graph_tools_msgs REQUIRED)
find_package(relnav_msgs REQUIRED)
find_package(spark_dsg REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(CURL REQUIRED)
find_package(yaml-cpp REQUIRED)

find_package(isaac_ros_nitros QUIET)
find_package(isaac_ros_nitros_image_type QUIET)
find_package(isaac_ros_managed_nitros QUIET)

# Pure Algorithm Core Library (strictly zero dependency on rclcpp::Node or ROS msgs)
add_library(dsg_reasoner_core SHARED
  src/subgraph_serializer.cpp
  src/free_space_goal_projector.cpp
  src/llm_http_client.cpp
)
target_include_directories(dsg_reasoner_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(dsg_reasoner_core PUBLIC
  spark_dsg::spark_dsg
  Eigen3::Eigen
  nlohmann_json::nlohmann_json
  CURL::libcurl
)

# ROS 2 ComposableNodes Library
add_library(dsg_reasoner_components SHARED
  src/keyframe_bow_component.cpp
  src/odom_covariance_adapter.cpp
  src/dense_loop_verifier.cpp
  src/keyframe_store.cpp
  src/global_tsdf_dsg_rebuilder.cpp
  src/map_corrector.cpp
  src/reasoner_bridge_node.cpp
)
target_include_directories(dsg_reasoner_components PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${OpenCV_INCLUDE_DIRS}
  ${DBoW2_INCLUDE_DIRS}
)
target_link_libraries(dsg_reasoner_components PUBLIC
  dsg_reasoner_core
  hydra::hydra
  ${OpenCV_LIBS}
  ${DBoW2_LIBRARIES}
  yaml-cpp
)
ament_target_dependencies(dsg_reasoner_components PUBLIC
  rclcpp
  rclcpp_components
  std_msgs
  sensor_msgs
  nav_msgs
  std_srvs
  message_filters
  geometry_msgs
  cv_bridge
  tf2
  tf2_ros
  tf2_eigen
  hydra_msgs
  pose_graph_tools_msgs
  relnav_msgs
)

if(isaac_ros_nitros_FOUND AND isaac_ros_nitros_image_type_FOUND AND isaac_ros_managed_nitros_FOUND)
  find_package(CUDAToolkit REQUIRED)
  find_package(vpi REQUIRED)
  target_link_libraries(dsg_reasoner_components PRIVATE vpi)
  find_path(CUDA_CCCL_INCLUDE_DIR cuda/std/complex
    HINTS ${CUDAToolkit_INCLUDE_DIRS} PATH_SUFFIXES cccl REQUIRED)
  target_include_directories(dsg_reasoner_components SYSTEM PRIVATE ${CUDA_CCCL_INCLUDE_DIR})
  target_link_libraries(dsg_reasoner_components PUBLIC CUDA::cudart)
  message(STATUS "dsg_reasoner_bridge: enabling managed NITROS keyframe input.")
  target_compile_definitions(dsg_reasoner_components PUBLIC RELNAV_HAS_NITROS=1)
  ament_target_dependencies(dsg_reasoner_components PUBLIC
    isaac_ros_nitros
    isaac_ros_nitros_image_type
    isaac_ros_managed_nitros
  )
else()
  message(STATUS "dsg_reasoner_bridge: using standard ROS 2 keyframe input.")
  target_compile_definitions(dsg_reasoner_components PUBLIC RELNAV_HAS_NITROS=0)
endif()

rclcpp_components_register_node(dsg_reasoner_components
  PLUGIN "dsg_reasoner_bridge::KeyframeBowComponent"
  EXECUTABLE keyframe_bow_node
)
rclcpp_components_register_node(dsg_reasoner_components
  PLUGIN "dsg_reasoner_bridge::ReasonerBridgeNode"
  EXECUTABLE reasoner_bridge_node
)

install(TARGETS dsg_reasoner_core dsg_reasoner_components
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/
  DESTINATION include
)
install(DIRECTORY config/
  DESTINATION share/${PROJECT_NAME}/config
)

if(BUILD_TESTING)
  enable_testing()
  add_executable(keyframe_mapping_test test/keyframe_mapping_test.cpp)
  target_link_libraries(keyframe_mapping_test PRIVATE dsg_reasoner_components)
  add_test(NAME keyframe_mapping COMMAND keyframe_mapping_test
    ${CMAKE_CURRENT_SOURCE_DIR}/../relnav_bringup/config/hydra_orin_indoor.yaml
    ${CMAKE_CURRENT_SOURCE_DIR}/../relnav_bringup/config/hydra_label_space.yaml)
endif()

ament_package()
