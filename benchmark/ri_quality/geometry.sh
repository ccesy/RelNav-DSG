#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
python="${SURFACE_PYTHON:-$HOME/Desktop/test/zed/zed_mini_demo/.venv/bin/python}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset PYTHONPATH LD_LIBRARY_PATH
"$python" -B surface.py --self-test
for root in "$@"; do
  for s in apartment_1 van-gogh-room skokloster-castle;do
    "$python" -B surface.py --scene "$s" --root "$root" >"$root/$s.surfacelog"
  done
done
