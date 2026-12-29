#!/usr/bin/env bash
# Explicitly isolated Gazebo-only control run. Source ROS, simulation and
# application overlays before executing. Never bridge this domain to a robot.
set -eo pipefail
cd "$(dirname "$(realpath "$0")")"
case_name=${1:?case}
mesh="$(realpath "$2")"
root="$(realpath -m "$3")"
backend=${4:-wam}
mkdir -p "$root"
export ROS_DOMAIN_ID=156 ROS_LOCALHOST_ONLY=1 IGN_PARTITION=follow_test_156
export IGN_GAZEBO_RESOURCE_PATH="$(ros2 pkg prefix --share indoor_go2)/..:$IGN_GAZEBO_RESOURCE_PATH"
export GZ_SIM_RESOURCE_PATH=$IGN_GAZEBO_RESOURCE_PATH
export FASTRTPS_DEFAULT_PROFILES_FILE="$(ros2 pkg prefix --share relnav_bringup)/config/fastdds_image_transport.xml"
engine=${RELNAV_TEST_YOLO:-$PWD/../../../.runtime/models/yolov8n-seg-fp16.engine}
python3 ../scripts/follow_world.py "$case_name" --mesh "$mesh" --wait 12 --output "$root/$case_name.sdf"
pids=()
function run_sim_process() {
    setsid "$@" >>"$root/$case_name-$backend.log" 2>&1 &
    pids+=("$!")
}
function stop_sim_processes() {
    for pid in "${pids[@]}"; do kill -INT -- "-$pid" 2>/dev/null || true; done
    sleep 3
    for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
}
trap stop_sim_processes EXIT
run_sim_process ign gazebo -s -r --headless-rendering "$root/$case_name.sdf"
run_sim_process ros2 launch indoor_go2 go2.launch.py bridge_clock:=true ground_truth_topics:=true locomotion:=true
run_sim_process ros2 launch relnav_bringup relnav_go2.launch.py task_mode:=follow mode:=odom_only \
  start_simulation:=false use_taskset:=false yolo_engine_path:="$engine" follow_backend:="$backend" \
  follow_evidence_dir:="$root/evidence" cuvslam_site_packages:="$PWD/../../../../benchmark/cuv/.venv/lib/python3.10/site-packages"
python3 gazebo_follow_probe.py --case "$case_name" --output "$root/$case_name-$backend.csv"
