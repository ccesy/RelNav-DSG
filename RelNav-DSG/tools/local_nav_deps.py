"""Fetch the missing full-navigation binaries into this checkout only."""
from pathlib import Path
import gzip
import hashlib
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1] / ".runtime"
GPU = ROOT / "gpu"
CACHE = ROOT / "downloads"
REPO = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/"
MODEL = "qwen2.5-3b-instruct-q4_k_m.gguf"
MODEL_SHA = "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"
TRT = "10.3.0.26-1+cuda12.5"
CUDA_PKGS = ("cuda-nvcc", "cuda-nvvm", "cuda-crt", "cuda-cudart", "cuda-cudart-dev",
             "cuda-cccl", "cuda-driver-dev", "cuda-nvrtc", "cuda-nvml-dev")
TRT_PKGS = ("libnvinfer10", "libnvinfer-plugin10", "libnvonnxparsers10", "libnvinfer-bin",
            "libnvinfer-headers-dev", "libnvinfer-headers-plugin-dev",
            "libnvinfer-lean10", "libnvinfer-dispatch10", "libnvinfer-vc-plugin10")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def download(url, dest, sha=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and sha:
        if digest(dest) == sha:
            return
        raise RuntimeError(f"Existing file has a different checksum: {dest}")
    partial = dest.with_name(dest.name + ".part")
    cmd = ["curl", "-fSL", "--proto", "=https", "--connect-timeout", "15",
           "--retry", "2", "--output", str(partial)]
    if sha and partial.exists():
        cmd += ["-C", "-"]
    if subprocess.run(cmd + [url]).returncode:
        sys.exit(f"下载失败，检查网络后重试 {url}")
    if sha and digest(partial) != sha:
        partial.unlink()
        raise RuntimeError(f"Checksum mismatch: {url}")
    partial.replace(dest)


def packages(index):
    records = {}
    for paragraph in index.split("\n\n"):
        row = dict(line.split(": ", 1) for line in paragraph.splitlines()
                   if ": " in line and not line.startswith(" "))
        if row.get("Architecture") not in ("all", "amd64"):
            continue
        name = row.get("Package", "")
        version = row.get("Version", "")
        if name in TRT_PKGS and version == TRT:
            records[name] = row
        if name in {n + "-12-2" for n in CUDA_PKGS}:
            if name not in records or subprocess.run(
                    ["dpkg", "--compare-versions", version, "gt", records[name]["Version"]]).returncode == 0:
                records[name] = row
    missing = (set(TRT_PKGS) | {n + "-12-2" for n in CUDA_PKGS}) - records.keys()
    if missing:
        raise RuntimeError(f"NVIDIA package index missing: {sorted(missing)}")
    return records


def gpu():
    idx = CACHE / "Packages.gz"
    if not idx.exists():
        download(REPO + "Packages.gz", idx)
    with gzip.open(idx, "rt") as f:
        entries = packages(f.read())
    GPU.mkdir(parents=True, exist_ok=True)
    for name, row in sorted(entries.items()):
        filename = Path(row["Filename"]).name
        print("Extracting", filename, flush=True)
        dest = CACHE / filename
        download(REPO + filename, dest, row["SHA256"])
        # No dpkg installation, maintainer scripts or changes to /usr.
        subprocess.run(["dpkg-deb", "-x", str(dest), str(GPU)], check=True)
    for link, target in [(GPU / "usr/lib/x86_64-linux-gnu/libnvinfer.so", "libnvinfer.so.10"),
                         (GPU / "usr/local/cuda-12.2/lib64", "targets/x86_64-linux/lib"),
                         (GPU / "usr/local/cuda-12.2/include", "targets/x86_64-linux/include")]:
        if not os.path.lexists(link):
            link.symlink_to(target)
        if not link.exists():
            raise RuntimeError(f"Missing library or header path: {link}")


if __name__ == "__main__":
    if sys.argv[1:] == ["gpu"]:
        gpu()
    elif sys.argv[1:] == ["qwen"]:
        download("https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/" + MODEL,
                 ROOT / "models" / MODEL, MODEL_SHA)
    else:
        sys.exit("usage: local_nav_deps.py gpu|qwen")
