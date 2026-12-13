#!/usr/bin/env bash
# Build the project's pinned llama.cpp against project-local CUDA and cuBLAS.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
cuda="$PWD/.runtime/gpu/usr/local/cuda-12.2"
build="$PWD/.runtime/llama-gpu"
blas="$PWD/.runtime/cublas/nvidia/cublas"
mkdir -p .runtime/cublas "$build/tmp"
export TMPDIR="$build/tmp"
if [[ ! -e "$blas/lib/libcublas.so.12" || ! -e "$blas/lib/libcublasLt.so.12" || ! -e "$blas/include/cublas_v2.h" ]]; then
    # Reuse the verified NVIDIA wheel as a library archive, never install it into Python.
    /usr/bin/python3 - <<'PY'
from pathlib import Path
import hashlib, subprocess, zipfile
out = Path(".runtime/cublas")
url = "https://files.pythonhosted.org/packages/37/6d/121efd7382d5b0284239f4ab1fc1590d86d34ed4a4a2fdb13b30ca8e5740/nvidia_cublas_cu12-12.1.3.1-py3-none-manylinux1_x86_64.whl"
sha = "ee53ccca76a6fc08fb9701aa95b6ceb242cdaab118c3bb152af4e579af792728"
def verified(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest() == sha
wheel = None
for p in (Path.home()/'.cache/pip/http-v2').rglob('*.body'):
    if 400_000_000 < p.stat().st_size < 420_000_000 and verified(p):
        wheel = p
        break
if wheel is None:
    wheel = out / url.rsplit("/",1)[-1]
    subprocess.run(["curl","-fSL","--retry","2","--proto","=https","-o",str(wheel),url],check=True)
    if not verified(wheel):
        raise SystemExit("cuBLAS checksum mismatch")
with zipfile.ZipFile(wheel) as z:
    for name in z.namelist():
        if name.startswith('nvidia/cublas/include/') or name.endswith(('libcublas.so.12', 'libcublasLt.so.12', '/License.txt','/LICENSE')):
            z.extract(name, out)
PY
fi
if [[ ! -x "$cuda/bin/nvcc" || ! -x "$cuda/nvvm/bin/cicc" ]]; then
    echo 'Run tools/local_nav_deps.py gpu first.' >&2
    exit 1
fi
# llama.cpp uses the NVML header and dynamically loads the host driver library.
nvml="$PWD/.runtime/llama-gpu-nvml"
if [[ ! -f "$nvml/usr/local/cuda-12.2/targets/x86_64-linux/include/nvml.h" && ! -f "$cuda/include/nvml.h" ]]; then
    mkdir -p "$nvml"
    file="cuda-nvml-dev-12-2_12.2.140-1_amd64.deb"
    curl -fsSL --retry 2 --proto '=https' -o "$nvml/$file" "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/$file"
    echo "aa6e07133997f16845723077d75980804b3462526894743c11dca9a9dd433ab6  $nvml/$file" | sha256sum -c -
    dpkg-deb -x "$nvml/$file" "$nvml"
fi
if [[ ! -e "$cuda/include/nvml.h" ]]; then
    export CPATH="$nvml/usr/local/cuda-12.2/targets/x86_64-linux/include${CPATH:+:$CPATH}"
fi
export CUDACXX="$cuda/bin/nvcc" PATH="$cuda/bin:$PATH"
export LD_LIBRARY_PATH="$cuda/lib64:$blas/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -S src/third_party/llama.cpp -B "$build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCUDAToolkit_ROOT="$cuda" -DCMAKE_CUDA_ARCHITECTURES=89-real \
    -DCMAKE_CUDA_FLAGS="-I$blas/include" \
    -DCUDA_cublas_LIBRARY="$blas/lib/libcublas.so.12" -DCUDA_cublasLt_LIBRARY="$blas/lib/libcublasLt.so.12" \
    -DGGML_CUDA=ON -DGGML_CUDA_FA_QUANTS=f16-f16 -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_NATIVE=ON
cmake --build "$build" --target llama-server -j "${JOBS:-4}"
"$build/bin/llama-server" --list-devices
