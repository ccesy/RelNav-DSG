cmake_minimum_required(VERSION 3.18)
project(trt_semseg_ros LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    set(CMAKE_CUDA_ARCHITECTURES 87)
  else()
    set(CMAKE_CUDA_ARCHITECTURES 86 87 89)
  endif()
endif()

# Select the architecture before CUDA compiler initialization supplies its default.
enable_language(CUDA)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
    $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
  )
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(relnav_msgs REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(message_filters REQUIRED)
find_package(OpenCV 4 REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(CUDAToolkit REQUIRED)

# Use managed NITROS when its complete image subscription interface is installed.
find_package(isaac_ros_nitros QUIET)
find_package(isaac_ros_nitros_image_type QUIET)
find_package(isaac_ros_managed_nitros QUIET)

# Locate TensorRT headers and libraries (JetPack 6 / CUDA target paths)
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
  HINTS
    ${CUDAToolkit_INCLUDE_DIRS}
    /usr/include
    /usr/include/aarch64-linux-gnu
    /usr/include/x86_64-linux-gnu
    /usr/local/cuda/include
)
find_library(TENSORRT_LIBRARY nvinfer
  HINTS
    ${CUDAToolkit_LIBRARY_DIR}
    /usr/lib/aarch64-linux-gnu
    /usr/lib/x86_64-linux-gnu
    /usr/local/cuda/lib64
)

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY)
  message(FATAL_ERROR "TensorRT (NvInfer.h / libnvinfer) is required by trt_semseg_ros.")
endif()

# One DSO for both consumers. The process-local cache is shared across plugins.
add_library(relnav_dinov2_trt SHARED src/shared_dinov2_trt_engine.cpp src/cuda_preprocess.cu)
target_include_directories(relnav_dinov2_trt PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include> ${OpenCV_INCLUDE_DIRS} PRIVATE ${TENSORRT_INCLUDE_DIR})
target_link_libraries(relnav_dinov2_trt PUBLIC CUDA::cudart ${OpenCV_LIBS} PRIVATE ${TENSORRT_LIBRARY})
install(TARGETS relnav_dinov2_trt EXPORT dino_export LIBRARY DESTINATION lib)
ament_export_targets(dino_export HAS_LIBRARY_TARGET)
ament_export_libraries(relnav_dinov2_trt)
ament_export_include_directories(include)
ament_export_dependencies(CUDAToolkit OpenCV)

# Pure Algorithm Core Library (strictly decoupled from rclcpp::Node)
add_library(trt_yolo_seg_core SHARED
  src/trt_yolo_seg_engine.cpp
)
target_include_directories(trt_yolo_seg_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${TENSORRT_INCLUDE_DIR}
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(trt_yolo_seg_core PUBLIC
  relnav_dinov2_trt
  CUDA::cudart
  ${TENSORRT_LIBRARY}
  ${OpenCV_LIBS}
)

add_library(rgbd_sync_relay_component SHARED src/rgbd_sync_relay_component.cpp)
ament_target_dependencies(rgbd_sync_relay_component PUBLIC rclcpp rclcpp_components sensor_msgs message_filters)
rclcpp_components_register_node(rgbd_sync_relay_component
  PLUGIN "trt_semseg_ros::RgbdSyncRelayComponent" EXECUTABLE rgbd_sync_relay_node)
install(TARGETS rgbd_sync_relay_component LIBRARY DESTINATION lib)

# ROS 2 component with managed NITROS or standard image transport.
add_library(trt_seg_component SHARED
  src/trt_seg_component.cpp
)
target_include_directories(trt_seg_component PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(trt_seg_component PUBLIC
  trt_yolo_seg_core
  yaml-cpp
)
ament_target_dependencies(trt_seg_component PUBLIC
  rclcpp
  rclcpp_components
  sensor_msgs
  message_filters
  cv_bridge
)

if(isaac_ros_nitros_FOUND AND isaac_ros_nitros_image_type_FOUND AND isaac_ros_managed_nitros_FOUND)
  find_package(vpi REQUIRED)
  target_link_libraries(trt_seg_component PRIVATE vpi)
  find_path(CUDA_CCCL_INCLUDE_DIR cuda/std/complex
    HINTS ${CUDAToolkit_INCLUDE_DIRS} PATH_SUFFIXES cccl REQUIRED)
  target_include_directories(trt_seg_component SYSTEM PRIVATE ${CUDA_CCCL_INCLUDE_DIR})
  message(STATUS "trt_semseg_ros: enabling managed NITROS image input.")
  target_compile_definitions(trt_seg_component PUBLIC RELNAV_HAS_NITROS=1)
  ament_target_dependencies(trt_seg_component PUBLIC
    isaac_ros_nitros
    isaac_ros_nitros_image_type
    isaac_ros_managed_nitros
  )
else()
  message(STATUS "trt_semseg_ros: using standard ROS 2 image input.")
  target_compile_definitions(trt_seg_component PUBLIC RELNAV_HAS_NITROS=0)
endif()

rclcpp_components_register_node(trt_seg_component
  PLUGIN "trt_semseg_ros::TrtSegComponent"
  EXECUTABLE trt_seg_node
)

add_library(cuda_elevation_core SHARED src/cuda_elevation_core.cu)
target_include_directories(cuda_elevation_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(cuda_elevation_core PUBLIC CUDA::cudart)

add_library(cuda_elevation_map SHARED src/cuda_elevation_map.cpp)
target_link_libraries(cuda_elevation_map PUBLIC cuda_elevation_core)
ament_target_dependencies(cuda_elevation_map PUBLIC rclcpp rclcpp_components sensor_msgs
  geometry_msgs relnav_msgs tf2_eigen tf2_ros)
rclcpp_components_register_node(cuda_elevation_map
  PLUGIN "trt_semseg_ros::CudaElevationMap"
  EXECUTABLE cuda_elevation_node)

install(TARGETS trt_yolo_seg_core trt_seg_component cuda_elevation_core cuda_elevation_map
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
  add_executable(vision_engine_test test/vision_engine_test.cpp)
  target_link_libraries(vision_engine_test PRIVATE trt_yolo_seg_core)
  add_test(NAME vision_engine_test COMMAND vision_engine_test)
  set_tests_properties(vision_engine_test PROPERTIES SKIP_RETURN_CODE 77)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(cuda_elevation_core_test test/cuda_elevation_core_test.cpp)
  target_link_libraries(cuda_elevation_core_test cuda_elevation_core)
endif()

ament_package()
