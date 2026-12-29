#!/usr/bin/env bash
# Stationary Go2, no control writer. Load the simulation and ROS overlays first.
set -eo pipefail
cd "$(dirname "$(realpath "$0")")"
root="$(realpath -m "$1")"
mesh="$(realpath "$2")"
mkdir -p "$root"
export ROS_DOMAIN_ID=154 ROS_LOCALHOST_ONLY=1
export IGN_GAZEBO_RESOURCE_PATH="$(ros2 pkg prefix --share indoor_go2)/..:$IGN_GAZEBO_RESOURCE_PATH"
export GZ_SIM_RESOURCE_PATH=$IGN_GAZEBO_RESOURCE_PATH
export FASTRTPS_DEFAULT_PROFILES_FILE="$(ros2 pkg prefix --share relnav_bringup)/config/fastdds_image_transport.xml"
engine=${RELNAV_TEST_YOLO:-$PWD/../../../.runtime/models/yolov8n-seg-fp16.engine}
for name in ${CASES:-EXIT DT BFT_L BFT_R STT}; do
  export IGN_PARTITION="follow_test_154_${name}_$$"
  python3 ../scripts/follow_world.py "$name" --mesh "$mesh" --wait 7 --output "$root/$name.sdf"
  pids=()
  function run_sim_process() {
      setsid "$@" >>"$root/$name.log" 2>&1 &
      pids+=("$!")
  }
  function stop_sim_processes() {
      for pid in "${pids[@]}"; do kill -INT -- "-$pid" 2>/dev/null || true; done
      sleep 2
      for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  }
  trap stop_sim_processes EXIT
  run_sim_process ign gazebo -s -r --headless-rendering "$root/$name.sdf"
  run_sim_process ros2 launch indoor_go2 go2.launch.py bridge_clock:=true ground_truth_topics:=true locomotion:=true
  run_sim_process ros2 run trt_semseg_ros rgbd_sync_relay_node --ros-args -p rgb_topic:=/go2/camera/color/image_raw -p depth_topic:=/go2/camera/depth/image_rect_raw
  run_sim_process ros2 run trt_semseg_ros trt_seg_node --ros-args -p engine_path:="$engine" -p publish_static_labels:=false
  until_s=33
  if [[ $name == STT ]]; then until_s=50; fi
  python3 record_follow_inputs.py "$root/$name" --until "$until_s"
  stop_sim_processes
  trap - EXIT
done
