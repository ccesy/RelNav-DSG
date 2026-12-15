"""Replay Go2 stereo (+ IMU) with cuVSLAM 17.0.1 odometry or online SLAM."""
import argparse
import json
import time
from pathlib import Path

import cuvslam as cv
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parents[1] / "RelNav-DSG/src/relnav_bringup/config"


def load(name):
    return yaml.safe_load((CONFIG / name).read_text().removeprefix("%YAML:1.0"))


def pose(T):
    return cv.Pose(rotation=Rotation.from_matrix(T[:3, :3]).as_quat(), translation=T[:3, 3])


def setup(inertial, slam_config=None):
    cameras = load("go2_camchain.yaml")
    imu_from_left = np.array(cameras["cam0"]["T_imu_cam"])
    left_from_imu = np.linalg.inv(imu_from_left)
    base_from_imu = np.eye(4)
    base_from_imu[:3, 3] = [.327, 0., .055]
    base_from_left = base_from_imu @ imu_from_left
    cams = []
    for name in ("cam0", "cam1"):
        info = cameras[name]
        assert info["resolution"] == [640, 480] and not any(info["distortion_coeffs"])
        T = left_from_imu @ info["T_imu_cam"]
        cams.append(cv.Camera(size=info["resolution"], principal=info["intrinsics"][2:],
                              focal=info["intrinsics"][:2], rig_from_camera=pose(T)))
    np.testing.assert_allclose(T[:3, 3], [.05, 0, 0], atol=1e-9)
    np.testing.assert_allclose(base_from_left[:3, 2], [1., 0., 0.])
    imus = []
    if inertial:
        info = load("go2_imu.yaml")["imu0"]
        noise = {k: v for k, v in info.items() if k.endswith(("_random_walk", "_noise_density"))}
        imus.append(cv.ImuCalibration(rig_from_imu=pose(left_from_imu), frequency=info["update_rate"], **noise))
    modes = cv.Tracker.OdometryMode
    cfg = cv.Tracker.OdometryConfig(odometry_mode=modes.Inertial if inertial else modes.Multicamera,
                                    use_gpu=True, async_sba=False, rectified_stereo_camera=True)
    return cv.Tracker(cv.Rig(cams, imus), cfg, slam_config), base_from_left


def replay(path, mode, out, slam=False):
    inertial = mode == "inertial"
    cfg = cv.Tracker.SlamConfig(sync_mode=True, enable_reading_internals=True) if slam else None
    tracker, B = setup(inertial, cfg)
    left_from_base = np.linalg.inv(B)

    def body_row(stamp, p):
        # Transform both world and moving frames, including the camera lever arm.
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(p.rotation).as_matrix()
        T[:3, 3] = p.translation
        body = B @ T @ left_from_base
        return [stamp, *body[:3, 3], *Rotation.from_matrix(body[:3, :3]).as_quat()]

    if slam:
        # In v17.0.1 the first read enables subsequent snapshots in the C++ backend.
        tracker.get_pose_graph()
        tracker.get_slam_landmarks(cv.Tracker.SlamDataLayer.Map)
        odom, closures, optimizations = [], set(), set()
    stamps = np.loadtxt(path / "frames.txt", ndmin=1)
    times = np.rint(stamps * 1e9).astype(np.int64)
    assert len(times) and np.all(np.diff(times) > 0)
    images = [np.memmap(path / f"{side}.bin", dtype=np.uint8, mode="c").reshape(-1, 480, 640)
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
