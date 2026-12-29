"""Replay Go2 stereo (+ IMU) with cuVSLAM 17.0.1 odometry or online SLAM."""
import argparse
import json
import sys
import time
from pathlib import Path

import cuvslam as cv
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parents[1] / "RelNav-DSG/src/relnav_bringup/config"


sys.path.insert(0, str(CONFIG.parent / 'scripts'))
from go2_stereo import body_pose, setup


def replay(path, mode, out, slam=False):
    inertial = mode == "inertial"
    cfg = cv.Tracker.SlamConfig(sync_mode=True, enable_reading_internals=True) if slam else None
    # Historical 640 px recordings predate the 15 degree camera mount.
    width = (path / "left.bin").stat().st_size // (480 * np.loadtxt(path / "frames.txt", ndmin=1).size)
    if width not in (640, 848):
        raise ValueError("Unknown stereo recording width")
    legacy = dict(camchain="go2_camchain_legacy.yaml", pitch_rad=0.) if width == 640 else {}
    tracker, B = setup(CONFIG, inertial, cfg, **legacy)
    left_from_base = np.linalg.inv(B)

    def body_row(stamp, p):
        body = body_pose(p, B, left_from_base)
        return [stamp, *body[:3, 3], *Rotation.from_matrix(body[:3, :3]).as_quat()]

    if slam:
        # In v17.0.1 the first read enables subsequent snapshots in the C++ backend.
        tracker.get_pose_graph()
        tracker.get_slam_landmarks(cv.Tracker.SlamDataLayer.Map)
        odom, closures, optimizations = [], set(), set()
    stamps = np.loadtxt(path / "frames.txt", ndmin=1)
    times = np.rint(stamps * 1e9).astype(np.int64)
    assert len(times) and np.all(np.diff(times) > 0)
    images = [np.memmap(path / f"{side}.bin", dtype=np.uint8, mode="c").reshape(-1, 480, width)
              for side in ("left", "right")]
    assert all(len(x) == len(times) for x in images)
    imu = np.loadtxt(path / "imu.txt", ndmin=2) if inertial else np.empty((0, 7))
    imu_times = np.rint(imu[:, 0] * 1e9).astype(np.int64)
    assert np.all(np.diff(imu_times) > 0)
    failed, rows, j = [], [], 0
    start = time.perf_counter()
    for i, t in enumerate(times):
        while j < len(imu) and imu_times[j] <= t:
            tracker.register_imu_measurement(0, cv.ImuMeasurement(
                timestamp_ns=int(imu_times[j]), linear_accelerations=imu[j, 1:4],
                angular_velocities=imu[j, 4:7]))
            j += 1
        result, map_pose = tracker.track(int(t), [x[i] for x in images])
        if result.world_from_rig is None:
            failed.append(i)
            continue
        local = body_row(stamps[i], result.world_from_rig.pose)
        if slam:
            odom.append(local)
            rows.append(body_row(stamps[i], map_pose))
            # The API retains only the latest ten applied closures.
            closures.update(p.timestamp_ns for p in tracker.get_loop_closure_poses())
            metrics = tracker.get_slam_metrics()
            if metrics.pgo_status:
                optimizations.add(metrics.timestamp_ns)
        else:
            rows.append(local)
    stats = dict(mode=mode, sequence=path.name, input_frames=len(times), output_poses=len(rows),
                 failed_indices=failed, imu_used=j, replay_s=time.perf_counter() - start,
                 version=cv.get_version()[0], use_gpu=True)
    out.mkdir(exist_ok=True, parents=True)
    if slam:
        graph = tracker.get_pose_graph()
        landmarks = tracker.get_slam_landmarks(cv.Tracker.SlamDataLayer.Map)
        stats.update(slam_config=str(cfg), graph_nodes=len(graph.nodes), graph_edges=len(graph.edges),
                     map_landmarks=len(landmarks.landmarks), loop_closures=len(closures),
                     loop_closure_ns=sorted(closures), reported_pgo_ns=sorted(optimizations))
        np.savetxt(out / (path.name + ".odom.tum"), odom, fmt="%.9f")
    np.savetxt(out / (path.name + ".tum"), rows, fmt="%.9f")
    (out / (path.name + ".json")).write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequences", nargs="+", type=Path)
    parser.add_argument("--mode", choices=["stereo", "inertial", "both"], default="both")
    parser.add_argument("--slam", action="store_true", help="record online SLAM and paired odometry")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or (HERE.parent / "slam_640x480_30fps/cuv" if args.slam else HERE / "results")
    for seq in args.sequences:
        if not (seq / "DONE").is_file():
            parser.error(f"incomplete recording: {seq}")
        for mode in (["stereo", "inertial"] if args.mode == "both" else [args.mode]):
            replay(seq, mode, output / mode, args.slam)
