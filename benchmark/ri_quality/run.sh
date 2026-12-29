#!/usr/bin/env bash
# 使用全新目录串行复测，避免并发争用导致传感器样本丢失。
set -eo pipefail
cd "$(dirname "$0")"
base_dir="$(realpath -m "${1:-.runtime/eval_$(date +%Y%m%d_%H%M%S)}")"
if [[ -e "$base_dir" ]]; then echo "Use a new directory: $base_dir" >&2; exit 2; fi
mkdir -p "$base_dir/ri10"
root="$base_dir/ri10"
scenes=(apartment_1 van-gogh-room skokloster-castle)
env -u LD_LIBRARY_PATH -u PYTHONPATH HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet \
  "${HABITAT_PYTHON:-$HOME/anaconda3/envs/habitat/bin/python}" -B render.py --root "$root" --offsets floor_offsets.yaml > "$root/render.log" 2>&1
source env.sh
python3 -B replay.py --root "$root" "${scenes[@]}" >"$root/replay.log" 2>&1
bash diagnostics.sh "$root" >"$root/diagnostic.log" 2>&1
for set in repeat isolated; do
  target="$base_dir/$set"
  mkdir -p "$target"
  ln -s "$root/data" "$target/data"
  ln -s "$root/extrinsics.txt" "$target/extrinsics.txt"
  if [[ "$set" == repeat ]]; then
    ROS_DOMAIN_ID=195 python3 -B replay.py --root "$target" "${scenes[@]}" >"$target/replay.log" 2>&1
    bash geometry.sh "$target"
  else
    python3 -B replay.py --root "$target" skokloster-castle >"$target/replay.log" 2>&1
    env -u LD_LIBRARY_PATH -u PYTHONPATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
      "${SURFACE_PYTHON:-$HOME/Desktop/test/zed/zed_mini_demo/.venv/bin/python}" -B surface.py \
      --scene skokloster-castle --root "$target" >"$target/geo.log"
  fi
done
bash finish.sh "$root" "$base_dir/results"
python3 -B viewer.py "$base_dir/results"
echo "Report: $base_dir/results/viewer.html"
