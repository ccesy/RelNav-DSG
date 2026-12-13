"""Synthetic VIO checks independent of ROS and Gazebo."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from vio_metrics import evaluate


def trajectory(t, speed=1.0, spin=0.0):
    rows = np.zeros((len(t), 8))
    rows[:, 0] = t
    rows[:, 1] = speed * t
    rows[:, 4:] = Rotation.from_euler('z', spin * t, degrees=True).as_quat()
    return rows


class MetricsTest(unittest.TestCase):
    def test_frame_change_sampling_and_quaternion_sign(self):
        truth = trajectory(np.arange(0.01, 2.0, 0.02), spin=200)
        est = trajectory(np.arange(0, 2.01, 0.02), spin=200)
        offset = Rotation.from_euler('z', 180, degrees=True)
        est[:, 1:4] = offset.apply(est[:, 1:4]) + [3, 4, 5]
        est[:, 4:] = (offset * Rotation.from_quat(est[:, 4:])).as_quat()
        est[::2, 4:] *= -1
        stats, gt, aligned = evaluate(truth, est)
        np.testing.assert_allclose(gt[:, :4], aligned[:, :4], atol=1e-12)
        self.assertEqual(stats['samples'], 100)
        for key in ('ate_rmse_m', 'yaw_rmse_deg', 'rpe_1s_rmse_deg', 'rpe_1s_rmse_m'):
            self.assertAlmostEqual(stats[key], 0.0)

    def test_drift_is_not_scaled_away(self):
        t = np.arange(201) / 100
        stats, _, _ = evaluate(trajectory(t), trajectory(t, speed=1.1))
        self.assertAlmostEqual(stats['distance_m'], 2.0)
        self.assertAlmostEqual(stats['endpoint_error_m'], 0.2)
        self.assertAlmostEqual(stats['ate_rmse_m'], 0.1 * np.sqrt(np.mean(t**2)))
        self.assertAlmostEqual(stats['rpe_1s_rmse_m'], 0.1)
        self.assertEqual(stats['rpe_pairs'], 101)

    def test_relative_motion_uses_body_frame(self):
        t = np.arange(201) / 100
        stats, _, _ = evaluate(trajectory(t), trajectory(t, spin=90))
        self.assertAlmostEqual(stats['rpe_1s_rmse_deg'], 90)
        expected = 2 * np.sin(np.pi / 4 * t[:101])
        self.assertAlmostEqual(stats['rpe_1s_rmse_m'], np.sqrt(np.mean(expected**2)))

    def test_gap_and_no_extrapolation(self):
        gt = trajectory(np.arange(0, 0.41, 0.01))
        est = trajectory(np.array([0.1, 0.15, 0.25, 0.3]))
        stats, truth, _ = evaluate(gt, est)
        expected = np.r_[np.arange(10, 16), np.arange(25, 31)] / 100
        np.testing.assert_allclose(truth[:, 0], expected)
        self.assertEqual(stats['rpe_pairs'], 0)
        self.assertIsNone(stats['rpe_1s_rmse_deg'])
        self.assertIsNone(stats['rpe_1s_rmse_m'])

    def test_invalid_inputs(self):
        gt = trajectory(np.arange(10) / 100)
        for bad in (gt[:1], gt[::-1], trajectory(gt[:, 0] + 2),
                    np.zeros((3, 8)), gt * np.nan):
            with self.assertRaises(ValueError):
                evaluate(gt, bad)


if __name__ == '__main__':
    unittest.main()
