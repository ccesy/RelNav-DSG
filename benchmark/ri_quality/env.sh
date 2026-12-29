#!/usr/bin/env bash
# 只加载当前 ReLNav 依赖，独立于运行中的 Gazebo 与实机通信域。
base="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
nav="$base/../../RelNav-DSG"
source /opt/ros/humble/setup.bash
source "$nav/.runtime/r5/install/setup.bash"
export ROS_DOMAIN_ID=194 ROS_LOCALHOST_ONLY=1 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:$LD_LIBRARY_PATH:$base/../rtab/local/opt/ros/humble/lib/$(uname -m)-linux-gnu"
export FASTRTPS_DEFAULT_PROFILES_FILE="$nav/src/relnav_bringup/config/fastdds_image_transport.xml"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
