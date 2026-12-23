# Sourced from relnav.sh after ROS Humble and indoor_bringup are loaded.
models="$PWD/.runtime/models"
model="${RELNAV_GGUF:-$models/qwen2.5-3b-instruct-q4_k_m.gguf}"
llama="$PWD/.runtime/llama-gpu/bin/llama-server"
blas="$PWD/.runtime/cublas/nvidia/cublas/lib"
backend="${RELNAV_SEGMENTATION:-trt}"
if [[ "$backend" == cpu ]]; then llama="$PWD/build-llama/bin/llama-server"; fi
server="${LLAMA_SERVER_BIN-$llama}"
gpu="$PWD/.runtime/gpu/usr"
cuda="$gpu/local/cuda-12.2"
trt="$gpu/lib/x86_64-linux-gnu"
engine="$models/yolov8n-seg-fp16.engine"

if [[ $action == build-cpu ]]; then
    colcon --log-base .runtime/cpulog build --base-paths tools/cpu_semseg \
        --build-base .runtime/cpubuild --install-base .runtime/cpu \
        --cmake-args -DOpenCV_DIR=/usr/local/lib/cmake/opencv4
    exit 0
fi

if [[ "$backend" == trt || $action == setup-gpu ]]; then
    export LD_LIBRARY_PATH="$trt:$cuda/lib64:$blas:${LD_LIBRARY_PATH:-}"
fi
if [[ $action == setup-gpu ]]; then
    nvidia-smi -L
    trtexec="$gpu/src/tensorrt/bin/trtexec"
    if [[ ${RELNAV_INCREMENTAL:-0} != 1 || ! -x "$trtexec" || ! -x "$cuda/bin/nvcc" || ! -e "$trt/libnvinfer.so" ]]; then
        /usr/bin/python3 tools/local_nav_deps.py gpu
    fi
    export CUDACXX="$cuda/bin/nvcc" PATH="$cuda/bin:$PATH"
    export MAKEFLAGS="-j${JOBS:-3}" CMAKE_BUILD_PARALLEL_LEVEL="${JOBS:-3}"
    colcon --log-base .runtime/trt-log build --build-base .runtime/trt-build \
        --install-base .runtime/trt --base-paths src/trt_semseg_ros --symlink-install --cmake-args \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
        -DOpenCV_DIR="$opencv" -DCUDAToolkit_ROOT="$cuda" \
        -DTENSORRT_INCLUDE_DIR="$gpu/include/x86_64-linux-gnu" \
        -DTENSORRT_LIBRARY="$trt/libnvinfer.so"
    if [[ ${RELNAV_INCREMENTAL:-0} != 1 || ! -s "$engine" || "$models/yolov8n-seg.onnx" -nt "$engine" ]]; then
        "$trtexec" --onnx="$models/yolov8n-seg.onnx" \
            --fp16 --inputIOFormats=fp16:chw --saveEngine="$engine.tmp"
        mv "$engine.tmp" "$engine"
    fi
    if [[ -z ${LLAMA_SERVER_BIN+x} ]]; then
        bash tools/build_llama_gpu.sh
    fi
    exit 0
fi

if [[ $action == prepare ]]; then
    if [[ -n "$server" && -z ${RELNAV_GGUF:-} ]]; then
        /usr/bin/python3 tools/local_nav_deps.py qwen
    fi
    exec ./relnav.sh full "$@"
fi

if [[ -f install/local_setup.bash ]]; then
    source install/local_setup.bash
elif [[ -f .runtime/patrol/install/setup.bash && -f .runtime/patrol/ros-install/local_setup.bash ]]; then
    source .runtime/patrol/install/setup.bash
    source .runtime/patrol/ros-install/local_setup.bash
    # The workstation patrol overlay links against the existing local GTSAM build.
    export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$PWD/../benchmark/rtab/local/opt/ros/humble/lib/$(uname -m)-linux-gnu"
else
    echo '未找到已安装的 ROS 工作区，请先运行 ./relnav.sh build' >&2
    exit 1
fi
if [[ -x "$prefix/lib/ov_msckf/run_subscribe_msckf" ]]; then
    export AMENT_PREFIX_PATH="$prefix:$AMENT_PREFIX_PATH"
    export LD_LIBRARY_PATH="$prefix/lib:$LD_LIBRARY_PATH"
fi
if [[ $action == map-switch || $action == map-rollback ]]; then
    exec /usr/bin/python3 tools/map_change.py "${action#map-}" "$@"
fi
is_patrol=0
if [[ $action == patrol || " $* " == *" mode:=localization "* ]]; then
    is_patrol=1
    server=""
    args=()
    for arg in "$@"; do
        if [[ $arg == --run-now ]]; then arg=run_immediately:=true; fi
        args+=("$arg")
    done
    set -- "${args[@]}"
fi
if [[ $action == patrol && " $* " != *" mode:="* ]]; then
    set -- "mode:=localization" "$@"
fi
case "$backend" in
    cpu)
        if (( ! is_patrol )); then
            if [[ ! -f .runtime/cpu/local_setup.bash ]]; then
                echo '请运行 ./relnav.sh build-cpu' >&2
                exit 1
            fi
            source .runtime/cpu/local_setup.bash
            set -- "onnx_path:=$models/yolov8n-seg.onnx" "$@"
        fi
        ;;
    trt)
        if [[ -f .runtime/trt/local_setup.bash ]]; then
            source .runtime/trt/local_setup.bash
        elif (( ! is_patrol )); then
            echo 'GPU 分割尚未就绪，请运行 ./relnav.sh setup-gpu' >&2
            exit 1
        fi
        if (( ! is_patrol )); then
            if [[ ! -s "$engine" ]]; then
                echo 'GPU 分割引擎尚未就绪，请运行 ./relnav.sh setup-gpu' >&2
                exit 1
            fi
            set -- "yolo_engine_path:=$engine" "$@"
        fi
        ;;
    *) echo 'RELNAV_SEGMENTATION 只支持 cpu 或 trt' >&2; exit 1 ;;
esac
if [[ -n "$server" ]]; then
    if [[ ! -x "$server" ]]; then echo "找不到 llama-server $server" >&2; exit 1; fi
    if [[ ! -s "$model" && " $* " != *" --show-args "* && " $* " != *" llama_model_path:="* ]]; then
        echo "缺少 $model，请运行 ./relnav.sh prepare 或指定 RELNAV_GGUF。" >&2
        exit 1
    fi
    set -- "llama_server_bin:=$server" "llama_model_path:=$model" "$@"
fi
if (( ! is_patrol )) || [[ -f install/local_setup.bash ]]; then
    set -- "bow_vocabulary_path:=$models/ORBvoc.yml.gz" "$@"
fi
exec ros2 launch relnav_bringup relnav_go2.launch.py "segmentation:=$backend" "$@"
