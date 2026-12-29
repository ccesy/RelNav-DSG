#!/usr/bin/env bash
# Rebuild every consumer of the extended ROS messages in the same overlay.
set -eo pipefail
cd "$(dirname "$(realpath "$0")")/.."
source /opt/ros/humble/setup.bash
mkdir -p .runtime/r5
touch .runtime/COLCON_IGNORE
if [[ -f install/local_setup.bash ]]; then
    source install/local_setup.bash
elif [[ -f .runtime/patrol/install/local_setup.bash ]]; then
    source .runtime/patrol/install/local_setup.bash
fi
deps="$PWD/../benchmark/rtab/local/opt/ros/humble"
if [[ -d "$deps/lib/cmake/GTSAM" && $(uname -m) == x86_64 ]]; then
    export CMAKE_PREFIX_PATH="${CMAKE_PREFIX_PATH:-}:$deps"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$deps/lib/x86_64-linux-gnu"
fi
export PATH="/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export MAKEFLAGS="-j${JOBS:-2}" CMAKE_BUILD_PARALLEL_LEVEL="${JOBS:-2}"
sm="${SM:-}"
if [[ -z "$sm" ]]; then
    if [[ $(uname -m) == aarch64 ]]; then
        sm=87
    else
        sm=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
    fi
fi
colcon --log-base .runtime/r5/log build --build-base .runtime/r5/build \
    --install-base .runtime/r5/install --base-paths src/{relnav_msgs,trt_semseg_ros,relnav_pgo,topo_planner_exec,dsg_reasoner_bridge,relnav_trackwam,relnav_bringup} \
    --executor sequential --symlink-install --cmake-args -DCMAKE_CUDA_ARCHITECTURES="$sm" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DPython3_EXECUTABLE=/usr/bin/python3 \
    -DOpenCV_DIR="/usr/lib/$(uname -m)-linux-gnu/cmake/opencv4" "$@"
