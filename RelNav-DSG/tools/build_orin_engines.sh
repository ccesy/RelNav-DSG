#!/usr/bin/env bash
# Build plans on the target. An SM120 plan must never masquerade as an Orin build.
set -eo pipefail
cd "$(dirname "$(realpath "$0")")/.."
if [[ $(uname -m) != aarch64 || ! -r /proc/device-tree/model ]] ||
   ! grep -a -qi 'Orin' /proc/device-tree/model; then
    echo "未检测到 Jetson Orin，未生成或覆盖引擎。" >&2
    exit 2
fi
inputs=$(realpath "${1:?请指定包含五个 ONNX 的目录}")
for name in dinov2 salad plnet-fixed trackwam yolov8n-seg; do
    [[ -s "$inputs/$name.onnx" ]] || { echo "缺少 $name.onnx" >&2; exit 1; }
done
SM=87 ./relnav.sh build-r5
source .runtime/r5/install/setup.bash
mkdir -p .runtime/models
stage=$(mktemp -d .runtime/models/orin.XXXXXX)
for name in dinov2 salad plnet-fixed trackwam yolov8n-seg; do
    args=()
    plan="$name"
    if [[ $name == yolov8n-seg ]]; then
        args+=(--fp16-input)
        plan=yolov8n-seg-fp16
    elif [[ $name == plnet-fixed ]]; then
        plan=plnet
    fi
    ros2 run relnav_trackwam build_fp16_engine "$inputs/$name.onnx" "$stage/$plan.engine" "${args[@]}"
done
# No partially built plan becomes visible if a build fails. Keep existing plans
# for rollback, and promote only after the offline builder has closed all files.
mkdir "$stage/previous"
for file in "$stage"/*.engine; do
    dest=".runtime/models/$(basename "$file")"
    if [[ -e "$dest" ]]; then cp -p "$dest" "$stage/previous/"; fi
    mv "$file" "$dest"
done
sha256sum .runtime/models/{dinov2,salad,plnet,trackwam,yolov8n-seg-fp16}.engine > "$stage/sha256.txt"
echo "SM 87 构建记录和旧引擎存于 $stage"
