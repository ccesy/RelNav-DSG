#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")" && pwd)
libs="$root/.venv/lib/python3.10/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cusolver/lib:$libs/cusparse/lib:$libs/nvjitlink/lib:$libs/cuda_runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "$root/.venv/bin/python" -I "$root/diagnose_rw.py" "$@"
