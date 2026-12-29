#!/usr/bin/env bash
# Keep generated build files and runtime logs inside this directory.
set -eo pipefail
ENV_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ROS_LOG_DIR="$ENV_ROOT/.runtime/ros/log"
export IGN_LOG_PATH="$ENV_ROOT/.runtime/ignition"
export IGN_GAZEBO_RESOURCE_PATH="$ENV_ROOT/site/models${IGN_GAZEBO_RESOURCE_PATH:+:$IGN_GAZEBO_RESOURCE_PATH}"
export GZ_SIM_RESOURCE_PATH="$ENV_ROOT/site/models${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"
export SDF_PATH="$ENV_ROOT/site/worlds${SDF_PATH:+:$SDF_PATH}"
mkdir -p "$ROS_LOG_DIR" "$IGN_LOG_PATH"
if [[ ! -f /opt/ros/humble/setup.bash ]]; then
  echo '需要本机 ROS 2 Humble: /opt/ros/humble/setup.bash' >&2
  exit 1
fi
source /opt/ros/humble/setup.bash
build() (
  cd "$ENV_ROOT"
  command -v ign >/dev/null || { echo '缺少 Gazebo Fortress (ign gazebo)' >&2; exit 1; }
  colcon --log-base "$ENV_ROOT/log" build \
    --base-paths "$ENV_ROOT/site" "$ENV_ROOT/car" "$ENV_ROOT/go2" "$ENV_ROOT/bringup" \
    --build-base "$ENV_ROOT/build" --install-base "$ENV_ROOT/install" \
    --symlink-install --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
)
overlay() {
  [[ -f "$ENV_ROOT/install/setup.bash" ]] || build
  source "$ENV_ROOT/install/setup.bash"
}
action="${1:-run}"
[[ $# -eq 0 ]] || shift
case "$action" in
  build) build ;;
  build-ri) exec "$ENV_ROOT/ri/build.sh" ;;
  ri|check-ri|smoke-ri)
    # RI 使用独立插件、模型和通信域，默认 Go2 与小车不加载其依赖。
    root="$ENV_ROOT/ri"
    if [[ ! -f "$root/.build/libri_locomotion.so" ]]; then "$root/build.sh"; fi
    args=()
    if [[ "$action" == ri ]]; then args+=(--live); fi
    if [[ "$action" == smoke-ri ]]; then args+=(--ros-test); fi
    exec "$root/.venv/bin/python" -B "$root/scripts/gazebo_check.py" "${args[@]}" "$@" ;;
  run) overlay; exec ros2 launch indoor_bringup simulation.launch.py "$@" ;;
  headless) overlay; exec ros2 launch indoor_bringup simulation.launch.py gui:=false headless_rendering:=true "$@" ;;
  check) exec /usr/bin/python3 "$ENV_ROOT/scripts/validate_assets.py" "$@" ;;
  smoke) overlay; exec /usr/bin/python3 "$ENV_ROOT/scripts/smoke_test.py" "$@" ;;
  check-go2) overlay; exec /usr/bin/python3 "$ENV_ROOT/scripts/validate_go2.py" "$@" ;;
  smoke-go2) overlay; exec /usr/bin/python3 "$ENV_ROOT/scripts/smoke_go2.py" "$@" ;;
  teleop) overlay; exec ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args "$@" ;;
  *) echo "用法: $0 {build|run|headless|check|smoke|check-go2|smoke-go2|build-ri|ri|check-ri|smoke-ri|teleop} [参数]" >&2; exit 2 ;;
esac
