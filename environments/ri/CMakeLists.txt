cmake_minimum_required(VERSION 3.18)
project(indoor_ri LANGUAGES CXX)
find_package(ignition-gazebo6 REQUIRED)
get_filename_component(INDOOR "${CMAKE_CURRENT_SOURCE_DIR}/.assets" ABSOLUTE)
set(POLICY "${INDOOR}/Quadruped_Sim2real/src/quadruped_policy")
# 仅编译部署仓库的纯观测构造与历史排列。串口、RKNN、手柄和实机 FSM 不进入进程。
add_library(ri_locomotion SHARED src/velocity_policy.cpp
  "${POLICY}/src/observation_builder.cpp" "${POLICY}/src/observation_history.cpp")
target_compile_features(ri_locomotion PRIVATE cxx_std_17)
target_include_directories(ri_locomotion PRIVATE "${POLICY}/include" "${CMAKE_BINARY_DIR}/ort")
target_link_libraries(ri_locomotion PRIVATE ignition-gazebo6::ignition-gazebo6
  "${CMAKE_BINARY_DIR}/ort/libonnxruntime.so.1")
