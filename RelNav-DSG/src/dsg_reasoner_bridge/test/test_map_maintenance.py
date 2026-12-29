#!/usr/bin/env python3
"""Exercise the actual map maintenance CLI with two landing meshes and 18 real risers."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tempfile


def fixture(build, folder):
    # Reuse the already configured ROS dependency flags. Do not write to the
    # colcon build tree or install a fixture into a production workspace.
    source = Path(__file__).with_name("maintenance_fixture.cpp").resolve()
    cmake = build / "CMakeFiles/semantic_fixture.dir"
    obj = folder / "fixture.o"
    exe = folder / "fixture"
    flags = []
    for line in (cmake / "flags.make").read_text().splitlines():
        if line.startswith(("CXX_DEFINES =", "CXX_INCLUDES =")):
            flags.extend(shlex.split(line.split("=", 1)[1]))
    link = shlex.split((cmake / "link.txt").read_text())
    subprocess.run([link[0], "-std=c++17", *flags, "-c", source, "-o", obj], check=True)
    link[link.index("-o") - 1] = str(obj)
    link[link.index("-o") + 1] = str(exe)
    subprocess.run(link, cwd=build, check=True)
    subprocess.run([exe, folder / "maps"], check=True)


def exercise(build):
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        fixture(build, folder)
        root = folder / "maps"
        path = folder / "route.json"
        def metadata(name):
            return json.loads((root / name).read_text())

        def write_route(version, count, *, blocked=False, wrong=False):
            visits = [dict(checkpoint_id=f"point_{i}", floor_id="F2" if i % 2 else "F1",
                           submap_id="F2" if i % 2 else "F1",
                           position_map=[8., 0., 2.7] if i % 2 else [-.8, 0., 0.])
                      for i in range(count)]
            if wrong:
                visits[-1]["submap_id"] = "F99"
            zones = [dict(center_map_m=[3.6, 0., 1.35], radius_m=1.)] if blocked else []
            path.write_text(json.dumps(dict(route_id="step_test", revision=1, map_version=version,
                                            floor_id="F1", checkpoints=visits, forbidden_zones=zones)))

        def run(*args, fail=False):
            res = subprocess.run([build/"relnav_map_maintain", args[0], root, *args[1:]],
                                 text=True, capture_output=True)
            assert (res.returncode != 0) == fail, (args, res.stdout, res.stderr)
            print("rejected" if fail else "passed", args[0], res.stderr[:140].strip())

        def frozen():
            return {f: hashlib.sha256(f.read_bytes()).hexdigest() for f in root.rglob("v1/*")
                    if f.is_file()}

        before = frozen()
        for count in (1, 3, 12):
            write_route("v1", count)
            run("switch", "v1", path, "--check")
        for count, options in [(0, {}), (3, {"blocked": True}), (3, {"wrong": True})]:
            write_route("v1", count, **options)
            run("switch", "v1", path, "--check", fail=True)
        index = metadata("atlas_manifest.json")
        write_route("v1", 3)
        path.write_text(json.dumps(dict(json.loads(path.read_text()), legacy_places_only=True)))
        run("switch", "v1", path, "--check", fail=True)
        write_route("v2", 3, blocked=True)
        run("stage-submap", "F2", root/"review/versions/v2", path, fail=True)
        assert not (root/"versions/v2").exists()
        write_route("v2", 3)
        run("stage-submap", "F2", root/"review/versions/v2", path)
        assert metadata("active_version.json")["active_version"] == "v1"
        assert metadata("atlas_manifest.json") == index
        run("stage-submap", "F2", root/"review/versions/v2", path, fail=True)
        run("switch", "v2", path, "--check")
        run("switch", "v2", path)
        current = metadata("atlas_manifest.json")
        assert current["updated_submap"] == "F2" and current["edges"] == index["edges"]
        assert metadata("active_version.json")["active_version"] == "v2"
        assert (root/"submaps/F2/versions/v2/retrieval.cbor").read_bytes() != (
            root/"submaps/F2/versions/v1/retrieval.cbor").read_bytes()
        write_route("v1", 3)
        run("rollback", path)
        assert metadata("active_version.json")["active_version"] == "v1"
        assert metadata("atlas_manifest.json") == index and before == frozen()
        # A damaged neighbour cannot become active even if the primary is intact.
        (root/"submaps/F2/versions/v2/retrieval.cbor").write_bytes(b"damaged")
        write_route("v2", 3)
        run("switch", "v2", path, fail=True)
        assert metadata("active_version.json")["active_version"] == "v1"
        assert metadata("atlas_manifest.json") == index and before == frozen()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path, help="CMake build directory with BUILD_TESTING enabled")
    exercise(parser.parse_args().build.resolve())
