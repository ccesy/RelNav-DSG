#!/usr/bin/env bash
# 独立 RI 仿真入口。固定模型/ROS 参数，其余交给原有 RelNav 启动器。
set -eo pipefail
ri="$(cd -- "$(dirname -- "$(realpath "$0")")" && pwd)"
nav="$ri/../../RelNav-DSG"
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-187}" ROS_LOCALHOST_ONLY=1 PYTHONDONTWRITEBYTECODE=1
export IGN_IP=127.0.0.1
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$nav/src/relnav_bringup/config/fastdds_image_transport.xml}"
task="${1:-click}"
if (( $# )); then shift; fi
echo "RI simulation (localhost) ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
case "$task" in
  rviz)
    # R5 的 setup 同时加载编译时的 Hydra/Kimera 工作区，local_setup 不会加载父工作区。
    source "$ri/../install/setup.bash"
    source "$nav/.runtime/r5/install/setup.bash"
    export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$nav/../benchmark/rtab/local/opt/ros/humble/lib/$(uname -m)-linux-gnu"
    for package in kimera_pgmo_rviz hydra_visualizer; do
      ros2 pkg prefix "$package" >/dev/null || { echo "RViz 缺少 ROS 包 $package" >&2; exit 1; }
    done
    exec ros2 launch "$ri/scripts/ri_rviz.launch.py" "$@" ;;
  probe|bind|collect|view)
    source "$ri/../install/setup.bash"
    source "$nav/.runtime/r5/install/setup.bash"
    case "$task" in
      probe) exec /usr/bin/python3 -B "$ri/scripts/stage_probe.py" "$@" ;;
      bind) exec /usr/bin/python3 -B "$ri/scripts/bind_actor.py" "$@" ;;
      collect|view) exec /usr/bin/python3 -B "$ri/scripts/demo_motion.py" "$task" "$@" ;;
    esac ;;
  say)
    # DDS 已发现对应的正式推理节点后才发送，不能仅凭探针的订阅数量判断。
    export RI_INSTRUCTION="${1:-到椅子 O(0) 朝我这侧，单目标 anchor_ids=[\"O(0)\"], rel_frame=ROBOT_EGO, depth_offset_m=-1.45, lat_offset_m=-0.1}"
    exec /usr/bin/python3 -B - <<'PYTHON'
import os, time, rclpy
from std_msgs.msg import String
rclpy.init()
n=rclpy.create_node("ri_sim_instruction")
pub=n.create_publisher(String,"/relnav/instruction",1)
deadline=time.monotonic()+12.
while time.monotonic()<deadline:
    rclpy.spin_once(n,timeout_sec=.1)
    receivers=n.get_subscriptions_info_by_topic('/relnav/instruction')
    if ('ri_bridge' in n.get_node_names() and pub.get_subscription_count() and
            any(x.node_name=='reasoner_bridge_node' for x in receivers)):
        msg=String(data=os.environ['RI_INSTRUCTION'])
        pub.publish(msg)
        print(msg.data)
        pub.wait_for_all_acked(rclpy.duration.Duration(seconds=2))
        break
else:
    raise RuntimeError('Start the RI semantic simulation first')
n.destroy_node()
rclpy.shutdown()
PYTHON
    ;;
  save)
    # 在建图进程停稳后执行，重建失败不发布半成品。
    result=$(ros2 service call /relnav/rebuild_global_map std_srvs/srv/Trigger '{}')
    echo "$result"
    grep -q 'success=True' <<<"$result" || exit 1
    result=$(ros2 service call /relnav/publish_map_package std_srvs/srv/Trigger '{}')
    echo "$result"
    grep -q 'success=True' <<<"$result" || exit 1
    exit 0 ;;
  map|click|patrol|semantic|follow) ;;
  *) echo '用法: ./stack.sh {map|click|patrol|semantic|follow|rviz|collect|save|view|say|bind|probe} [参数]' >&2; exit 2 ;;
esac
if [[ ! -f "$ri/.build/libri_locomotion.so" ]]; then "$ri/build.sh"; fi
out="$ri/.build/sessions/$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$out"
echo "Output directory $out"
declare -A params=([robot]=ri4438 [world_profile]=near_texture_fast [use_taskset]=false
    [hydra_log_path]="$out/hydra" [mode]=localization [map_package_root]="$ri/demo/map"
    [task_mode]=click [x]=1.6)
case "$task" in
  map) params[mode]=mapping; params[task_mode]=manual; params[map_package_root]="$out/maps"; params[x]=0 ;;
  patrol)
    params[task_mode]=patrol
    params[patrol_route_path]="$ri/demo/route.json"
    params[patrol_evidence_dir]="$out/photos"
    params[patrol_ledger_path]="$out/patrol.sqlite3"
    params[run_immediately]=true ;;
  semantic)
    params[task_mode]=reasoner; params[vx_max]=0.25
    params[ri_display]=chair
    params[map_package_root]="$ri/demo/chair_map"
    export RI_PROCTHOR_MODEL="${RI_PROCTHOR_MODEL:-$HOME/Desktop/livo_sim/environments/procthor_val2}" ;;
  follow)
    params[mode]=odom_only; params[task_mode]=follow; params[x]=0
    params[ri_actor]=true; params[ri_camera_pitch_deg]=0; params[follow_evidence_dir]="$out/follow" ;;
esac
for arg in "$@"; do
    [[ "$arg" =~ ^([a-z][a-z0-9_]*):=(.*)$ ]] || { echo "Expected name:=value: $arg" >&2; exit 2; }
    key="${BASH_REMATCH[1]}"
    case "$key" in robot|target|start_simulation) echo 'RI simulation only' >&2; exit 2 ;; esac
    params[$key]="${BASH_REMATCH[2]}"
done
args=()
for key in "${!params[@]}"; do args+=("$key:=${params[$key]}"); done
exec "$nav/relnav.sh" full "${args[@]}"
