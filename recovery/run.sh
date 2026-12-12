#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
check_space
python3 recovery/verify.py
sha256sum -c .local/proof/build.sha256
sim=$(realpath "${RELNAV_SIM_ROOT:-../environments}/install")
export AMENT_PREFIX_PATH="$sim/indoor_go2:$sim/indoor_site:$sim/indoor_bringup:$local_root/install:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="$local_root/install/lib:$LD_LIBRARY_PATH"
export ROS_DOMAIN_ID=204 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export IGN_PARTITION="go2_clean_204_$$" IGN_IP=127.0.0.1 GZ_IP=127.0.0.1
export GZ_PARTITION="$IGN_PARTITION"
export FASTRTPS_DEFAULT_PROFILES_FILE="$PWD/src/relnav_bringup/config/fastdds_image_transport.xml"
export XDG_RUNTIME_DIR="$local_root/home/runtime"
mkdir -p -m 700 "$XDG_RUNTIME_DIR"
exec python3 recovery/route.py
