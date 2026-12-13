#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$(realpath "$0")")/guide"
source /opt/ros/humble/setup.bash
export PYTHONPATH="$(realpath ../../GuideNav):$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=$PWD/mpl
export ROS_LOG_DIR=$PWD/ros_logs ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=178 HF_HUB_OFFLINE=1
exec 9>../.ros-178.lock
flock -n 9 || { echo '已有闭环仿真使用 ROS 域 178' >&2; exit 1; }
export IGN_PARTITION=go2_trial_$(cat /proc/sys/kernel/random/uuid)
export GZ_PARTITION="$IGN_PARTITION"
exec venv/bin/python -u ../closed_loop.py "$@"
