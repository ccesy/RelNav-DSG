set -eo pipefail
cd "$(dirname "$BASH_SOURCE")/.."
local_root="$PWD/.local"
mkdir -p "$local_root"/{home,tmp,log,proof}
export HOME="$local_root/home" TMPDIR="$local_root/tmp" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$HOME/.cache" XDG_CONFIG_HOME="$HOME/.config" XDG_DATA_HOME="$HOME/.local/share"
export ROS_HOME="$HOME/.ros" ROS_LOG_DIR="$local_root/log/ros" GIT_OPTIONAL_LOCKS=0
export PATH=/usr/bin:/bin OPENBLAS_NUM_THREADS=1
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH LD_LIBRARY_PATH LD_PRELOAD PYTHONPATH ROS_PACKAGE_PATH
unset ROS_DISCOVERY_SERVER CYCLONEDDS_URI FASTDDS_DEFAULT_PROFILES_FILE FASTRTPS_DEFAULT_PROFILES_FILE
unset GZ_SIM_RESOURCE_PATH IGN_GAZEBO_RESOURCE_PATH IGN_GAZEBO_SYSTEM_PLUGIN_PATH GZ_SIM_SYSTEM_PLUGIN_PATH
source /opt/ros/humble/setup.bash
check_space() {
    if (( $(df -B1 --output=avail . | tail -1) < 1200000000 )); then
        echo "Disk reserve reached" >&2
        exit 1
    fi
}
