#!/usr/bin/env bash
# Run isolated local checks with a freshly built v2.1 overlay. The ROS tests
# use fake controller inputs and must never share a domain with a robot.
set -eo pipefail
cd "$(dirname "$(realpath "$0")")/.."
if [[ -f ../environments/install/setup.bash ]]; then source ../environments/install/setup.bash; fi
source .runtime/r5/install/setup.bash
export ROS_LOCALHOST_ONLY=1
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:$LD_LIBRARY_PATH:$PWD/../benchmark/rtab/local/opt/ros/humble/lib/$(uname -m)-linux-gnu"
export FASTRTPS_DEFAULT_PROFILES_FILE="$PWD/src/relnav_bringup/config/fastdds_image_transport.xml"
cache="$HOME/.cache/relnav-dsg"
if [[ -s "$cache/dinov2.engine" ]]; then export RELNAV_TEST_DINO="${RELNAV_TEST_DINO:-$cache/dinov2.engine}"; fi
if [[ -s "$cache/salad.engine" ]]; then export RELNAV_TEST_SALAD="${RELNAV_TEST_SALAD:-$cache/salad.engine}"; fi
if [[ -s "$cache/plnet.engine" ]]; then export RELNAV_TEST_PLNET="${RELNAV_TEST_PLNET:-$cache/plnet.engine}"; fi
if [[ -s "$cache/bus.jpg" ]]; then export RELNAV_TEST_IMAGE="${RELNAV_TEST_IMAGE:-$cache/bus.jpg}"; fi
if [[ -s .runtime/models/yolov8n-seg-fp16.engine ]]; then
    export RELNAV_TEST_YOLO="${RELNAV_TEST_YOLO:-$PWD/.runtime/models/yolov8n-seg-fp16.engine}"
fi
if [[ -s "$cache/trackwam.engine" ]]; then export RELNAV_TRACKWAM_ENGINE="${RELNAV_TRACKWAM_ENGINE:-$cache/trackwam.engine}"; fi
if [[ -s .runtime/r5/fixtures/trackwam.rgb.bin && -s .runtime/r5/fixtures/trackwam.uwb.bin ]]; then
    export RELNAV_TRACKWAM_FIXTURES="${RELNAV_TRACKWAM_FIXTURES:-$PWD/.runtime/r5/fixtures/trackwam}"
fi
for package in relnav_pgo trt_semseg_ros topo_planner_exec relnav_trackwam dsg_reasoner_bridge; do
    ctest --test-dir ".runtime/r5/build/$package" --output-on-failure --no-tests=error
done
for test in tools/test_{r5_launch,patrol,click_goal,vio_metrics,monitor_t12}.py; do python3 "$test"; done
ROS_DOMAIN_ID=176 python3 tools/test_patrol_services.py
ROS_DOMAIN_ID=175 python3 tools/test_rgbd_relay.py
ROS_DOMAIN_ID=174 python3 tools/test_follow_bridge.py
ROS_DOMAIN_ID=174 RELNAV_TEST_MAPPED=1 python3 tools/test_follow_bridge.py
ROS_DOMAIN_ID=172 python3 tools/p2_bridge.py --bridge "$PWD/.runtime/r5/install/topo_planner_exec/lib/topo_planner_exec/nav2_goal_bridge_node"
if [[ -f "$cache/ORBvoc.yml.gz" ]]; then
    python3 src/dsg_reasoner_bridge/test/atlas_route_smoke.py .runtime/r5/build/dsg_reasoner_bridge
    python3 src/dsg_reasoner_bridge/test/mask_timeout_smoke.py .runtime/r5/build/dsg_reasoner_bridge
fi
python3 src/dsg_reasoner_bridge/test/test_map_maintenance.py .runtime/r5/build/dsg_reasoner_bridge
