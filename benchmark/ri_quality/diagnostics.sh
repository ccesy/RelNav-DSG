#!/usr/bin/env bash
# 建图结果生成后，核对实际离地高度、光轴与量程口径和 GLB 渲染一致性。
set -eo pipefail
cd "$(dirname "$0")"
python="${SURFACE_PYTHON:-$HOME/Desktop/test/zed/zed_mini_demo/.venv/bin/python}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset PYTHONPATH LD_LIBRARY_PATH
r="$1"
mkdir -p "$r/scores"
"$python" -B clearance.py "$r"
for name in apartment_1 van-gogh-room skokloster-castle; do
  for i in {1..140}; do
    if grep -q "$name-1 exit 0" "$r/replay.log"; then break; fi
    sleep 2
  done
  "$python" -B surface.py --scene "$name" --root "$r" >"$r/$name.surfacelog"
  "$python" -B surface.py --scene "$name" --root "$r" --check-glb "$HOME/habitat-data/scene_datasets/habitat-test-scenes/$name.glb"
done
"$python" -B breakdown.py "$r"
bash control.sh "$r"
bash geometry.sh "$(dirname "$r")/pose_control"
bash pct.sh "$r"
