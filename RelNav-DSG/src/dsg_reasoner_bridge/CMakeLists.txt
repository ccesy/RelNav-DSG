cmake_minimum_required(VERSION 3.18)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64")
    set(CMAKE_CUDA_ARCHITECTURES 87)
  else()
    set(CMAKE_CUDA_ARCHITECTURES 86 89)
  endif()
endif()
if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS "/usr/local/cuda/bin/nvcc")
  set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")
endif()
project(dsg_reasoner_bridge LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>)
endif()
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

find_package(ament_cmake REQUIRED)
find_package(topo_planner_exec REQUIRED)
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
find_package(visualization_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(hydra_msgs REQUIRED)
find_package(pose_graph_tools_msgs REQUIRED)
find_package(relnav_msgs REQUIRED)
find_package(trt_semseg_ros REQUIRED)
find_package(spark_dsg REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_path(TENSORRT_INCLUDE_DIR NvInfer.h HINTS ${CUDAToolkit_INCLUDE_DIRS} REQUIRED)
find_library(TENSORRT_PLUGIN nvinfer_plugin HINTS ${CUDAToolkit_LIBRARY_DIR} /usr/local/cuda/lib64 REQUIRED)
find_library(TENSORRT_LIBRARY nvinfer HINTS ${CUDAToolkit_LIBRARY_DIR} /usr/local/cuda/lib64 REQUIRED)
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

# Standalone CUDA/CPU Dense Shared-SE(3) Alignment Core (zero dependency on rclcpp::Node)
add_library(cuda_dense_align_core SHARED
  src/cuda_dense_align_core.cu
)
target_include_directories(cuda_dense_align_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(cuda_dense_align_core PUBLIC
  Eigen3::Eigen
  CUDA::cudart
)

# ROS 2 ComposableNodes Library
add_library(dsg_reasoner_components SHARED
  src/salad_trt_extractor.cpp
  src/airslam_plnet_trt.cpp
  src/submap_manager.cpp
  src/apriltag_floor_anchor.cpp
  src/keyframe_bow_component.cpp
  src/odom_covariance_adapter.cpp
  src/dense_loop_verifier.cpp
  src/keyframe_store.cpp
  src/map_package.cpp
  src/map_localizer.cpp
  src/map_change_evaluator.cpp
  src/global_tsdf_dsg_rebuilder.cpp
  src/map_corrector.cpp
  src/reasoner_bridge_node.cpp
)
target_include_directories(dsg_reasoner_components PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${OpenCV_INCLUDE_DIRS}
  ${DBoW2_INCLUDE_DIRS}
  ${TENSORRT_INCLUDE_DIR}
)
target_link_libraries(dsg_reasoner_components PUBLIC
  dsg_reasoner_core
  cuda_dense_align_core
  hydra::hydra
  ${OpenCV_LIBS}
  ${DBoW2_LIBRARIES}
  ${TENSORRT_LIBRARY}
  ${TENSORRT_PLUGIN}
  yaml-cpp
)
ament_target_dependencies(dsg_reasoner_components PUBLIC
  topo_planner_exec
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
  trt_semseg_ros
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

add_executable(relnav_map_maintain src/relnav_map_maintain.cpp)
target_link_libraries(relnav_map_maintain PRIVATE dsg_reasoner_components)
ament_target_dependencies(relnav_map_maintain PUBLIC topo_planner_exec)

add_executable(foxglove_dsg_viz_node src/foxglove_dsg_viz_node.cpp)
target_link_libraries(foxglove_dsg_viz_node PRIVATE dsg_reasoner_core yaml-cpp)
ament_target_dependencies(foxglove_dsg_viz_node PUBLIC
  rclcpp
  hydra_msgs
  relnav_msgs
  visualization_msgs
  geometry_msgs
  std_msgs
)

install(TARGETS relnav_map_maintain foxglove_dsg_viz_node DESTINATION lib/${PROJECT_NAME})

install(TARGETS dsg_reasoner_core cuda_dense_align_core dsg_reasoner_components
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/
  DESTINATION include
)
install(PROGRAMS scripts/prepare_plnet.py scripts/train_salad.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config/
  DESTINATION share/${PROJECT_NAME}/config
)

if(BUILD_TESTING)
  enable_testing()
  add_executable(semantic_fixture EXCLUDE_FROM_ALL test/semantic_fixture.cpp)
  target_link_libraries(semantic_fixture PRIVATE dsg_reasoner_components)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(vision_recovery_test test/vision_recovery_test.cpp)
  target_link_libraries(vision_recovery_test dsg_reasoner_components)
  ament_add_gtest(submap_apriltag_reloc_test test/submap_apriltag_reloc_test.cpp)
  target_link_libraries(submap_apriltag_reloc_test dsg_reasoner_components)
  add_executable(p2_replay EXCLUDE_FROM_ALL test/p2_replay.cpp)
  target_link_libraries(p2_replay PRIVATE dsg_reasoner_components)

  add_executable(keyframe_mapping_test test/keyframe_mapping_test.cpp)
  target_link_libraries(keyframe_mapping_test PRIVATE dsg_reasoner_components)
  add_test(NAME keyframe_mapping COMMAND keyframe_mapping_test
    ${CMAKE_CURRENT_SOURCE_DIR}/../relnav_bringup/config/hydra_orin_indoor.yaml
    ${CMAKE_CURRENT_SOURCE_DIR}/../relnav_bringup/config/hydra_label_space.yaml)

  add_executable(cuda_dense_align_core_test test/cuda_dense_align_core_test.cpp)
  target_link_libraries(cuda_dense_align_core_test PRIVATE dsg_reasoner_components cuda_dense_align_core)
  add_test(NAME cuda_dense_align_core_test COMMAND cuda_dense_align_core_test)
endif()

ament_package()
