"""Go2 rectified stereo geometry shared by online and fixed-input tracking."""
import cuvslam as cv
import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def load(config, name):
    return yaml.safe_load((config / name).read_text().removeprefix("%YAML:1.0"))


def pose(T):
    return cv.Pose(rotation=Rotation.from_matrix(T[:3, :3]).as_quat(), translation=T[:3, 3])


def setup(config, inertial, slam_config=None):
    cameras = load(config, "go2_camchain.yaml")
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
        info = load(config, "go2_imu.yaml")["imu0"]
        noise = {k: v for k, v in info.items() if k.endswith(("_random_walk", "_noise_density"))}
        imus.append(cv.ImuCalibration(rig_from_imu=pose(left_from_imu), frequency=info["update_rate"], **noise))
    modes = cv.Tracker.OdometryMode
    cfg = cv.Tracker.OdometryConfig(odometry_mode=modes.Inertial if inertial else modes.Multicamera,
                                    use_gpu=True, async_sba=False, rectified_stereo_camera=True)
    return cv.Tracker(cv.Rig(cams, imus), cfg, slam_config), base_from_left



def body_pose(pose, base_from_left, left_from_base):
    # The same lever arm transforms the initial world and the moving rig.
    rig = np.eye(4)
    rig[:3, :3] = Rotation.from_quat(pose.rotation).as_matrix()
    rig[:3, 3] = pose.translation
    return base_from_left @ rig @ left_from_base
