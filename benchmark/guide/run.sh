#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source /opt/ros/humble/setup.bash
source venv/bin/activate
export PYTHONPATH="$(realpath ../../GuideNav):$PYTHONPATH"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=$PWD/mpl
export ROS_LOG_DIR=$PWD/ros_logs ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=96 HF_HUB_OFFLINE=1
exec python -u replay.py "$@"
