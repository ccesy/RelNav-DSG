#!/usr/bin/env bash
# 使用已编译的同一工作区与重建库，隔离诊断产物。
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
root="$(realpath "$1")"
out="$(dirname "$root")/pose_control"
mkdir -p "$out"
for name in extrinsics.txt data; do
  if [[ ! -e "$out/$name" ]]; then ln -s "$root/$name" "$out/$name"; fi
done
build="$nav/.runtime/r5/build/dsg_reasoner_bridge"
unit="$build/CMakeFiles/keyframe_mapping_test.dir"
(
 cd "$build"
 read -ra flags <<< "$(sed -n 's/^CXX_INCLUDES = //p' "$unit/flags.make")"
 read -ra libs <<< "$(sed 's/^.* -o keyframe_mapping_test  *//' "$unit/link.txt")"
 g++ -std=c++17 -O2 -DNDEBUG "${flags[@]}" "$base/pose_control.cpp" -o "$out/pose_control" "${libs[@]}"
)
for seq in "$root"/output/*-1; do
  dst="$out/output/$(basename "$seq")"
  mkdir -p "$dst/backend"
  "$out/pose_control" "$seq"/keyframes/* "$root/data/$(basename "$seq")/raw_gt.txt" "$root/extrinsics.txt" "$nav/src/relnav_bringup/config" "$dst/backend" > "$dst/run.log" 2>&1
  grep '^poses' "$dst/run.log"
done
