#!/usr/bin/env python3
"""Apply the exact workstation dependency patches against their pinned bases."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matches(repo, files):
    for name, checksum in files.items():
        path = repo / name
        if checksum is None:
            if path.exists():
                return False
        elif not path.is_file() or digest(path) != checksum:
            return False
    return True


def main():
    manifest = json.loads((ROOT / "local_modifications.json").read_text())["repositories"]
    pending = []
    for name, spec in sorted(manifest.items()):
        repo, patch = ROOT / name, ROOT / spec["patch"]
        if not repo.is_dir() or Path(git(repo, "rev-parse", "--show-toplevel")).resolve() != repo.resolve():
            raise SystemExit(f"{name}: missing dependency checkout; run vcs import first")
        if git(repo, "rev-parse", "HEAD") != spec["base_commit"]:
            raise SystemExit(f"{name}: checkout differs from the pinned upstream commit")
        if digest(patch) != spec["patch_sha256"]:
            raise SystemExit(f"{name}: patch checksum mismatch")
        if matches(repo, spec["file_sha256"]):
            print(f"{name}: already matches")
            continue
        git(repo, "apply", "--check", str(patch))
        pending.append((name, repo, patch, spec["file_sha256"]))
    for name, repo, patch, files in pending:
        git(repo, "apply", str(patch))
        if not matches(repo, files):
            raise SystemExit(f"{name}: patched file checksum mismatch")
        print(f"{name}: patch applied and verified")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.stderr.strip() or str(exc)) from exc
