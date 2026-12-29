# Sourced from relnav.sh after ROS Humble and indoor_bringup are loaded.
models="$PWD/.runtime/models"
model="${RELNAV_GGUF:-$models/qwen2.5-3b-instruct-q4_k_m.gguf}"
llama="$PWD/.runtime/llama-gpu/bin/llama-server"
if [[ ! -x "$llama" && -x .runtime/r5/llama/llama-server ]]; then llama="$PWD/.runtime/r5/llama/llama-server"; fi
backend="${RELNAV_SEGMENTATION:-trt}"
if [[ "$backend" == cpu ]]; then llama="$PWD/build-llama/bin/llama-server"; fi
server="${LLAMA_SERVER_BIN-$llama}"
engine="$models/yolov8n-seg-fp16.engine"

if [[ $action == build-cpu ]]; then
    colcon --log-base .runtime/cpulog build --base-paths tools/cpu_semseg \
        --build-base .runtime/cpubuild --install-base .runtime/cpu \
        --cmake-args -DOpenCV_DIR=/usr/local/lib/cmake/opencv4
    exit 0
fi

if [[ $action == setup-gpu ]]; then
    # Build for the installed CUDA / TensorRT, including SM 120. Do not mix
    # a private CUDA 12 runtime with the system CUDA used by the shared engine.
    ./relnav.sh build-r5 "$@"
    source .runtime/r5/install/setup.bash
    export LD_LIBRARY_PATH="/usr/local/cuda/lib64:$LD_LIBRARY_PATH"
    mkdir -p "$models"
    onnx="$models/yolov8n-seg.onnx"
    if [[ ! -s "$onnx" ]]; then onnx="$HOME/.cache/relnav-dsg/yolov8n-seg.onnx"; fi
    if [[ ! -s "$onnx" ]]; then echo "缺少 YOLO ONNX 文件 $onnx" >&2; exit 1; fi
    if command -v trtexec >/dev/null; then
        trtexec --onnx="$onnx" --fp16 --inputIOFormats=fp16:chw --saveEngine="$engine.tmp"
    else
        ros2 run relnav_trackwam build_fp16_engine "$onnx" "$engine.tmp" --fp16-input
    fi
    mv "$engine.tmp" "$engine"
    exit 0
fi

if [[ $action == prepare ]]; then
    if [[ -n "$server" && -z ${RELNAV_GGUF:-} ]]; then
        /usr/bin/python3 tools/local_nav_deps.py qwen
    fi
    exec ./relnav.sh full task_mode:=reasoner "$@"
fi

if [[ -f install/local_setup.bash ]]; then
    source install/local_setup.bash
elif [[ -f .runtime/patrol/install/local_setup.bash ]]; then
    source .runtime/patrol/install/local_setup.bash
    export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$PWD/../benchmark/rtab/local/opt/ros/humble/lib/$(uname -m)-linux-gnu"
fi
if [[ -f .runtime/r5/install/local_setup.bash ]]; then
    source .runtime/r5/install/local_setup.bash
fi
if ! ros2 pkg prefix relnav_trackwam >/dev/null 2>&1; then
    echo '缺少 v2.1 工作区，请先运行 ./relnav.sh build-r5 或完整构建。' >&2
    exit 1
fi
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:$LD_LIBRARY_PATH"
if [[ -x "$prefix/lib/ov_msckf/run_subscribe_msckf" ]]; then
    export AMENT_PREFIX_PATH="$prefix:$AMENT_PREFIX_PATH"
    export LD_LIBRARY_PATH="$prefix/lib:$LD_LIBRARY_PATH"
fi
if [[ $action == map-switch || $action == map-rollback ]]; then
    exec /usr/bin/python3 tools/map_change.py "${action#map-}" "$@"
fi
# Shortcuts provide defaults only. Explicit launch arguments always win.
mode=mapping
task=''
case "$action" in
    patrol) mode=localization; task=patrol ;;
    semantic) mode=localization; task=reasoner ;;
    follow) mode=localization; task=follow ;;
esac
args=()
for arg in "$@"; do
    case "$arg" in
        target:=*) continue ;;
        mode:=*) mode="${arg#mode:=}" ;;
        task_mode:=*) task="${arg#task_mode:=}" ;;
        --run-now) args+=("run_immediately:=true") ;;
        *) args+=("$arg") ;;
    esac
done
if [[ "$backend" == cpu && $mode != odom_only ]]; then
    source .runtime/cpu/local_setup.bash
fi
defaults=("mode:=$mode" "segmentation:=$backend")
if [[ "$mode" != odom_only && " $* " != *" map_package_root:="* ]]; then
    defaults+=("map_package_root:=${RELNAV_MAP_ROOT:-$HOME/.cache/relnav-dsg/maps}")
fi
if [[ -n "$task" ]]; then defaults+=("task_mode:=$task"); fi
if [[ -s "$models/ORBvoc.yml.gz" ]]; then defaults+=("bow_vocabulary_path:=$models/ORBvoc.yml.gz"); fi
if [[ -s "$engine" ]]; then defaults+=("yolo_engine_path:=$engine"); fi
if [[ -s "$models/yolov8n-seg.onnx" ]]; then defaults+=("onnx_path:=$models/yolov8n-seg.onnx"); fi
if [[ $target == sim && -d "$PWD/../benchmark/cuv/.venv/lib/python3.10/site-packages" ]]; then
    defaults+=("cuvslam_site_packages:=$PWD/../benchmark/cuv/.venv/lib/python3.10/site-packages")
fi
if [[ "$task" == reasoner ]]; then
    # An empty value selects an externally managed local llama-server.
    if [[ -x "$server" ]]; then
        defaults+=("llama_server_bin:=$server")
    elif [[ -z ${LLAMA_SERVER_BIN+x} ]] && command -v llama-server >/dev/null; then
        defaults+=("llama_server_bin:=$(command -v llama-server)")
    fi
    if [[ -s "$model" ]]; then defaults+=("llama_model_path:=$model"); fi
fi
launch_file=relnav_go2.launch.py
if [[ $target == hw ]]; then launch_file=relnav_full.launch.py; fi
exec ros2 launch relnav_bringup "$launch_file" "${defaults[@]}" "${args[@]}"
