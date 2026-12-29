#!/usr/bin/env bash
# 单独构建，现有 Go2/小车工作区不会引入 RI 的依赖。
set -eo pipefail
cd "$(dirname "$(realpath "$0")")"
if [[ ! -x .venv/bin/python ]]; then
  uv venv --python /usr/bin/python3 --system-site-packages .venv
fi
uv pip install --python .venv/bin/python -r requirements.txt
if [[ ! -d .assets ]]; then .venv/bin/python -B scripts/extract.py; fi
mkdir -p .build/ort
# Sim2real 随附的是 aarch64 库。主机只使用同版本 CPU wheel 和相应 API 头文件。
while read -r digest name; do
  if ! echo "$digest  .build/ort/$name" | sha256sum -c --status; then
    curl -fsSL --retry 2 --max-time 40 "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.23.2/include/onnxruntime/core/session/$name" -o ".build/ort/$name"
  fi
done < ort.sha256
(cd .build/ort && sha256sum -c ../../ort.sha256)
lib=$(.venv/bin/python -c 'import pathlib, onnxruntime; print((pathlib.Path(onnxruntime.__file__).parent/"capi/libonnxruntime.so.1.23.2").resolve(strict=True))')
ln -sfn "$lib" .build/ort/libonnxruntime.so.1
cmake -S . -B .build -DCMAKE_BUILD_TYPE=Release
cmake --build .build --parallel 2
