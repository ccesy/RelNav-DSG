"""Go2 rectified stereo geometry shared by online and fixed-input tracking."""
import cuvslam as cv
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

R_FLU_RDF = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def load(config, name):
    return yaml.safe_load((config / name).read_text().removeprefix("%YAML:1.0"))


def pose(T):
    return cv.Pose(rotation=Rotation.from_matrix(T[:3, :3]).as_quat(), translation=T[:3, 3])


def setup(config, inertial, slam_config=None, *, camchain="go2_camchain.yaml",
          imu_xyz=(.327, 0., .055), pitch_rad=np.deg2rad(15), imu_config="go2_imu.yaml"):
    cameras = load(config, camchain)
    imu_from_left = np.array(cameras["cam0"]["T_imu_cam"], dtype=float)
    left_from_imu = np.linalg.inv(imu_from_left)
    base_from_imu = np.eye(4)
    # Optical camchains express T_imu_cam in RDF; rotate into FLU base_link before pitch.
    mount_rot = Rotation.from_euler('y', pitch_rad).as_matrix()
    if np.trace(imu_from_left[:3, :3]) > 2.0:
        mount_rot = mount_rot @ R_FLU_RDF
    base_from_imu[:3, :3] = mount_rot
    base_from_imu[:3, 3] = imu_xyz
    base_from_left = base_from_imu @ imu_from_left
    cams = []
    for name in ("cam0", "cam1"):
        info = cameras[name]
        if info["resolution"] != cameras["cam0"]["resolution"] or any(info["distortion_coeffs"]):
            raise ValueError("cuVSLAM requires a rectified stereo pair of equal size")
        T = left_from_imu @ info["T_imu_cam"]
        cams.append(cv.Camera(size=info["resolution"], principal=info["intrinsics"][2:],
                              focal=info["intrinsics"][:2], rig_from_camera=pose(T)))
    if T[0, 3] <= 0 or not np.allclose(T[1:3, 3], 0, atol=1e-4):
        raise ValueError("Invalid rectified stereo baseline")
    imus = []
    if inertial:
        info = load(config, imu_config)["imu0"]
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
