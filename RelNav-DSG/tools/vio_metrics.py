"""Go2 base-pose error metrics. Rows are [t_seconds, x, y, z, qx, qy, qz, qw]."""
import numpy as np
from scipy.spatial.transform import Rotation


def _poses(rows):
    a = np.asarray(rows, dtype=float)
    if a.ndim != 2 or a.shape[1] != 8 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError('轨迹需至少两条有效的八列位姿数据')
    if np.any(np.diff(a[:, 0]) <= 0):
        raise ValueError('时间戳应严格递增，请将仿真重置前后的数据分开评估')
    if np.any(np.linalg.norm(a[:, 4:], axis=1) < 1e-8):
        raise ValueError('轨迹含无效的零四元数')
    return a


def _sample(a, t):
    """Interpolate inside the time range only, accepting exact hits across gaps."""
    stamps = a[:, 0]
    right = np.searchsorted(stamps, t).clip(max=len(a) - 1)
    left = np.maximum(right - 1, 0)
    gap = stamps[right] - stamps[left]
    valid = ((t >= stamps[0]) & (t <= stamps[-1])
             & ((gap <= 0.050000001) | (stamps[right] == t)))
    if not valid.any():
        return valid, np.empty((0, 8))
    lo, hi = a[left[valid]], a[right[valid]]
    f = np.divide(t[valid] - lo[:, 0], gap[valid],
                  out=np.zeros(len(lo)), where=gap[valid] > 0)[:, None]
    xyz = lo[:, 1:4] + f * (hi[:, 1:4] - lo[:, 1:4])
    # Relative rotation vectors take the short arc even if quaternion signs flip.
    r0 = Rotation.from_quat(lo[:, 4:])
    delta = r0.inv() * Rotation.from_quat(hi[:, 4:])
    rot = r0 * Rotation.from_rotvec(f * delta.as_rotvec())
    return valid, np.column_stack((t[valid], xyz, rot.as_quat()))


def _yaw(rot):
    forward = rot.as_matrix()[:, :, 0]
    return np.arctan2(forward[:, 1], forward[:, 0])


def _rmse(values):
    return float(np.sqrt(np.mean(np.square(values))))


def _relative(start, end):
    inv = Rotation.from_quat(start[:, 4:]).inv()
    return (inv.apply(end[:, 1:4] - start[:, 1:4]),
            inv * Rotation.from_quat(end[:, 4:]))


def evaluate(gt, vio):
    """Return (stats, paired truth, aligned VIO) on the truth time grid.

    Freeze translation and yaw at the first pair. No scale fitting or subsequent
    realignment. Distance is the 3D polyline length of the paired truth samples.
    RPE compares body-relative motions over exactly one second, omitting end
    poses requiring extrapolation or interpolation across more than 50 ms.
    """
    gt, vio = _poses(gt), _poses(vio)
    matched, est = _sample(vio, gt[:, 0])
    truth = gt[matched]
    if len(truth) < 2:
        raise ValueError('同步位姿不足两组，请检查仿真时间和数据间隙')
    gt_yaw = _yaw(Rotation.from_quat(truth[:, 4:]))
    rot = Rotation.from_quat(est[:, 4:])
    align = Rotation.from_euler('z', gt_yaw[0] - _yaw(rot[:1])[0])
    est[:, 1:4] = align.apply(est[:, 1:4] - est[0, 1:4]) + truth[0, 1:4]
    rot = align * rot
    est[:, 4:] = rot.as_quat()

    errors = np.linalg.norm(est[:, 1:4] - truth[:, 1:4], axis=1)
    dyaw = _yaw(rot) - gt_yaw
    for_time = truth[:, 0] + 1.0
    pairs, gt_end = _sample(truth, for_time)
    trans_rmse = rot_rmse = None
    if pairs.any():
        _, est_end = _sample(est, for_time)
        gt_d, gt_r = _relative(truth[pairs], gt_end)
        est_d, est_r = _relative(est[pairs], est_end)
        # Norm of the translation in inv(T_gt_rel) * T_est_rel is rotation invariant.
        trans_rmse = _rmse(np.linalg.norm(est_d - gt_d, axis=1))
        rot_rmse = _rmse(np.rad2deg((gt_r.inv() * est_r).magnitude()))

    stats = dict(
        samples=len(truth),
        duration_s=float(truth[-1, 0] - truth[0, 0]),
        distance_m=float(np.linalg.norm(np.diff(truth[:, 1:4], axis=0), axis=1).sum()),
        ate_rmse_m=_rmse(errors),
        endpoint_error_m=float(errors[-1]),
        yaw_rmse_deg=_rmse(np.rad2deg(np.arctan2(np.sin(dyaw), np.cos(dyaw)))),
        rpe_pairs=int(pairs.sum()),
        rpe_1s_rmse_m=trans_rmse,
        rpe_1s_rmse_deg=rot_rmse,
    )
    return stats, truth, est
