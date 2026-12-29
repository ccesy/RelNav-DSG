#!/usr/bin/env bash
# ROS 2 Humble on Ubuntu 22.04. Run outside Conda.
set -eo pipefail
cd "$(dirname "$(realpath "$0")")"
if [[ -n ${CONDA_PREFIX:-} ]]; then
    echo '请先执行 conda deactivate，再使用系统 ROS 2。' >&2
    exit 1
fi
source /opt/ros/humble/setup.bash
mkdir -p .runtime/ros
touch .runtime/COLCON_IGNORE
export ROS_LOG_DIR="$PWD/.runtime/ros"
export PYTHONDONTWRITEBYTECODE=1
action=${1:-map}
if (( $# )); then shift; fi
if [[ $action == build-r5 ]]; then
    exec tools/build_r5.sh "$@"
fi
if [[ $action == eval-vio ]]; then
    exec /usr/bin/python3 tools/eval_vio.py "$@"
fi
if [[ $action == rtf ]]; then
    exec /usr/bin/python3 tools/measure_rtf.py
fi
# Hardware must not require or implicitly build a Gazebo workspace.
target=sim
case "$action" in
  hw-*) target=hw; action=${action#hw-} ;;
esac
for arg in "$@"; do
    if [[ "$arg" == target:=* ]]; then target=${arg#target:=}; fi
done
if [[ $target != hw && $target != sim ]]; then echo "target:=sim | target:=hw" >&2; exit 2; fi
if [[ $target == sim ]]; then
# Prefer the shared simulator beside this checkout. Keep old nested checkouts usable.
if [[ -z ${RELNAV_ENV_ROOT:-} ]]; then
    RELNAV_ENV_ROOT="$PWD/../environments"
    if [[ ! -x "$RELNAV_ENV_ROOT/run.sh" && -x "$PWD/environments/run.sh" ]]; then
        RELNAV_ENV_ROOT="$PWD/environments"
    fi
fi
if [[ ! -x "$RELNAV_ENV_ROOT/run.sh" ]]; then
    echo "找不到 Go2 仿真环境 $RELNAV_ENV_ROOT/run.sh，请设置 RELNAV_ENV_ROOT" >&2
    exit 1
fi
RELNAV_ENV_ROOT="$(realpath "$RELNAV_ENV_ROOT")"
if [[ ! -f "$RELNAV_ENV_ROOT/install/setup.bash" ]] ||
   { [[ $action =~ ^(full|map|patrol|semantic|follow|vio)$ ]] &&
     [[ ! -f "$RELNAV_ENV_ROOT/install/indoor_site/share/indoor_site/worlds/indoor_site_fast.sdf" ]] &&
     [[ " $* " != *" start_simulation:=false "* ]]; }; then
    "$RELNAV_ENV_ROOT/run.sh" build
fi
source "$RELNAV_ENV_ROOT/install/setup.bash"
fi
prefix="$PWD/.runtime/vio"
opencv=/usr/lib/$(uname -m)-linux-gnu/cmake/opencv4
case "$action" in
  build-vio|build)
    if [[ $action == build ]]; then
        /usr/bin/python3 src/third_party/apply_local_patches.py
        repo=src/third_party/ianvs
        patch="$PWD/tools/ianvs-humble.patch"
        if ! git -C "$repo" apply --reverse --check "$patch" 2>/dev/null; then
            git -C "$repo" apply --check "$patch"
            git -C "$repo" apply "$patch"
        fi
        export MAKEFLAGS="-j${JOBS:-2}" CMAKE_BUILD_PARALLEL_LEVEL="${JOBS:-2}"
        for dep in pmc spectra tinyply nanoflann; do
            if [[ -d ".runtime/deps/$dep" ]]; then
                set -- "-DFETCHCONTENT_SOURCE_DIR_${dep^^}=$PWD/.runtime/deps/$dep" "$@"
            fi
        done
        colcon build --base-paths src --packages-up-to hydra_ros hydra_visualizer kimera_pgmo_rviz dbow2 \
            --symlink-install --parallel-workers 2 --cmake-args \
            -DOpenCV_DIR="$opencv" -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release \
            -DPython3_EXECUTABLE=/usr/bin/python3 "$@"
        # Use the system CUDA and TensorRT across all components, including DINOv2.
        ./relnav.sh build-r5 "$@"
        exit 0
    fi
    if ! git -C src/third_party/open_vins apply --reverse --check "$PWD/src/third_party/patches/open_vins.patch" 2>/dev/null; then
        echo 'OpenVINS 源码与快照补丁不匹配，请先检查本地改动。' >&2
        exit 1
    fi
    for p in ov_core ov_init ov_msckf; do
        b="$PWD/.runtime/build/$p"
        tests=OFF
        if [[ $p == ov_msckf ]]; then tests=ON; fi
        cmake -G Ninja -S "src/third_party/open_vins/$p" -B "$b" \
            -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_BUILD_TYPE=Release \
            '-DCMAKE_CXX_FLAGS_RELEASE=-O1 -g0 -DNDEBUG' -DOpenCV_DIR="$opencv" \
            -DPython3_EXECUTABLE=/usr/bin/python3 -DBUILD_TESTING="$tests"
        cmake --build "$b" -j "${JOBS:-4}"
        cmake --install "$b"
        if [[ $p == ov_core ]]; then
            export CMAKE_PREFIX_PATH="$prefix:${CMAKE_PREFIX_PATH:-/opt/ros/humble}"
            export AMENT_PREFIX_PATH="$prefix:$AMENT_PREFIX_PATH"
            export LD_LIBRARY_PATH="$prefix/lib:$LD_LIBRARY_PATH"
        fi
    done
    ctest --test-dir "$b" -R stationary --output-on-failure --no-tests=error
    ;;
  vio)
    if [[ ! -x "$prefix/lib/ov_msckf/run_subscribe_msckf" ]]; then
        echo '先运行 ./relnav.sh build-vio' >&2
        exit 1
    fi
    export AMENT_PREFIX_PATH="$prefix:$AMENT_PREFIX_PATH"
    export LD_LIBRARY_PATH="$prefix/lib:$LD_LIBRARY_PATH"
    exec ros2 launch "$PWD/tools/go2_vio.launch.py" "$@"
    ;;
  test-vio)
    export LLAMA_SERVER_BIN=''
    exec ./relnav.sh full task_mode:=click "$@"
    ;;
  cancel)
    exec ros2 service call /relnav/cancel_click std_srvs/srv/Trigger '{}'
    ;;
  rviz-vio)
    if [[ -f install/local_setup.bash ]]; then source install/local_setup.bash; fi
    exec rviz2 -d "$PWD/tools/vio.rviz" --ros-args -p use_sim_time:=true "$@"
    ;;
  feedback)
    if [[ -f .runtime/r5/install/setup.bash ]]; then
        source .runtime/r5/install/setup.bash
    else
        source install/local_setup.bash
    fi
    export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$PWD/src/relnav_bringup/config/fastdds_image_transport.xml}"
    exec /usr/bin/python3 tools/nav_feedback.py
    ;;
  rviz)
    exec rviz2 -d "$PWD/tools/go2.rviz" --ros-args -p use_sim_time:=true "$@"
    ;;
  check-gpu)
    if [[ -f .runtime/r5/install/setup.bash ]]; then
        source .runtime/r5/install/setup.bash
    else
        source install/local_setup.bash
    fi
    export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$PWD/src/relnav_bringup/config/fastdds_image_transport.xml}"
    exec /usr/bin/python3 tools/check_nav_gpu.py
    ;;
  full|map|semantic|follow|patrol|prepare|setup-gpu|build-cpu|map-switch|map-rollback)
    source tools/full_nav.sh
    ;;
  *) echo '用法: ./relnav.sh {build-vio|vio|build|build-cpu|setup-gpu|build-r5|prepare|full|map|semantic|follow|patrol|map-switch|map-rollback|check-gpu|feedback|rviz|test-vio|rviz-vio|cancel|rtf|eval-vio} [参数...]' >&2; exit 2 ;;
esac
