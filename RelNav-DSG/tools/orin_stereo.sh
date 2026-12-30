#!/usr/bin/env bash
# Standalone stereo odometry on JetPack 6. Run with bash, do not source.
set -eo pipefail
action=${1:-check}
case "$action" in
    check|prepare|run|monitor) ;;
    *) echo "Usage: $0 {check|prepare|run|monitor}" >&2; exit 2 ;;
esac
root=$(cd "$(dirname "$(realpath "$0")")/.." && pwd)
cd "$root"
base="$root/.runtime/orin-stereo"
prefix="$base/install"
modules="$base/cu12-17.0.1"
wheel='https://github.com/nvidia-isaac/cuVSLAM/releases/download/v17.0.1/cuvslam-17.0.1%2Bcu12-cp310-cp310-manylinux_2_35_aarch64.whl#sha256=d3ab8db351a16fb763b901738098b7fff6a1c3ada547a3d1c81cddea70731b83'
# Keep the caller's ROS domain and discovery settings, discard unrelated overlays.
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH
export PATH=/usr/local/cuda/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
if [[ $action == check ]]; then
    uname -m
    if [[ -f /etc/nv_tegra_release ]]; then head -1 /etc/nv_tegra_release; fi
    git rev-parse --short HEAD 2>/dev/null || true
    python3 --version
    nvcc --version | tail -2 || true
    dpkg-query -W libopencv-dev python3-opencv ros-humble-cv-bridge libnvinfer10 nvidia-jetpack 2>/dev/null || true
    if [[ -f /opt/ros/humble/lib/libcv_bridge.so ]]; then
        ldd /opt/ros/humble/lib/libcv_bridge.so | grep -E 'libopencv_core|not found' || true
    fi
    echo "ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}, ROS_LOCALHOST_ONLY=${ROS_LOCALHOST_ONLY:-0}"
fi
if [[ ! -r /opt/ros/humble/setup.bash ]]; then echo 'Missing ROS 2 Humble' >&2; exit 1; fi
source /opt/ros/humble/setup.bash
if [[ $action == monitor ]]; then
    exec ros2 topic hz /relnav/odom_base
fi
python3 - <<'PY'
import sys, cv2, numpy, scipy, yaml, rclpy, tf2_ros, message_filters
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
if sys.version_info[:2] != (3, 10):
    raise SystemExit('Expected system Python 3.10')
print('cv2', cv2.__version__, cv2.__file__, 'numpy', numpy.__version__, 'scipy', scipy.__version__)
PY
if [[ $action != check ]]; then
    [[ $(uname -m) == aarch64 && -r /etc/nv_tegra_release ]] || { echo 'Jetson ARM64 required' >&2; exit 1; }
    grep -q '^# R36 ' /etc/nv_tegra_release || { echo 'Expected Jetson Linux R36' >&2; exit 1; }
fi
if [[ $action == prepare ]]; then
    mkdir -p "$base"
    touch "$base/COLCON_IGNORE"
    if [[ ! -d "$modules" ]]; then
        stage=$(mktemp -d "$base/wheel.XXXXXXXX")
        python3 -m pip install --no-deps --target "$stage" "$wheel"
        mv -T "$stage" "$modules"
    fi
    cmake -S src/relnav_bringup -B "$base/build" -DCMAKE_INSTALL_PREFIX="$prefix" \
      -DPython3_EXECUTABLE=/usr/bin/python3 -DBUILD_TESTING=OFF
    cmake --build "$base/build" --target install --parallel 2
    cfg="${RELNAV_CALIB_DIR:-$HOME/relnav-data/calib}"
    mkdir -p "$cfg"
    cp -n src/relnav_bringup/config/kalibr_camchain_imucam.yaml "$cfg/kalibr_camchain_imucam.yaml.example"
    if [[ ! -e "$cfg/stereo.params.yaml.example" ]]; then
        cat > "$cfg/stereo.params.yaml.example" <<'YAML'
cuvslam_odom:
  ros__parameters:
    T_base_imu_xyz_m: [null, null, null]  # measured x, y, z in metres
    T_base_imu_pitch_rad: null            # measured pitch in radians
YAML
    fi
    echo "Fill in measured values in $cfg and save both files without .example"
fi
setup="$prefix/share/relnav_bringup/local_setup.bash"
if [[ ! -r "$setup" || ! -d "$modules" ]]; then
    echo "Stereo overlay not prepared. Run: bash tools/orin_stereo.sh prepare" >&2
    exit 1
fi
source "$setup"
export PYTHONPATH="$modules:${PYTHONPATH:-}"
for lib in cublas cusolver cusparse nvjitlink cuda_runtime; do
    if [[ -d "$modules/nvidia/$lib/lib" ]]; then
        export LD_LIBRARY_PATH="$modules/nvidia/$lib/lib:$LD_LIBRARY_PATH"
    fi
done
python3 - <<'PY'
from importlib.metadata import version
import cuvslam
if version('cuvslam') != '17.0.1+cu12':
    raise SystemExit('Expected cuvslam 17.0.1+cu12')
print('cuVSLAM', version('cuvslam'), cuvslam.__file__)
PY
if [[ $action == run ]]; then
    cfg="${RELNAV_CALIB_DIR:-$HOME/relnav-data/calib}"
    for path in "$cfg/kalibr_camchain_imucam.yaml" "$cfg/stereo.params.yaml"; do
        [[ -s "$path" ]] || { echo "Missing measured calibration: $path" >&2; exit 1; }
    done
    python3 - "$cfg/stereo.params.yaml" <<'PY'
import math, sys, yaml
params = yaml.safe_load(open(sys.argv[1]))['cuvslam_odom']['ros__parameters']
xyz = params['T_base_imu_xyz_m']
pitch = params['T_base_imu_pitch_rad']
if not isinstance(xyz, list) or len(xyz) != 3 or not all(isinstance(v, float) and math.isfinite(v) for v in [*xyz, pitch]):
    raise SystemExit('Provide three measured translations (m) and pitch (rad) as floating point values')
PY
    exec ros2 run relnav_bringup cuvslam_odom.py --ros-args \
        --params-file "$cfg/stereo.params.yaml" -p use_sim_time:=false \
        -p camchain_path:="$cfg/kalibr_camchain_imucam.yaml" -p inertial:=false
fi
