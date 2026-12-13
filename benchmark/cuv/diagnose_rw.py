"""Separate sensitivity test for the singular zero bias random-walk covariance."""
import runpy
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
track = runpy.run_path(str(here / 'track.py'))
original = track['load']


def regularized(name):
    calibration = original(name)
    if name == 'go2_imu.yaml':
        imu = calibration['imu0']
        # Fix the random-walk density to 0.2% of the numerical white-noise density
        # per second. A diagnostic assumption only, unrelated to trajectory truth.
        for sensor in ('accelerometer', 'gyroscope'):
            field = sensor + '_random_walk'
            assert imu[field] == 0.
            imu[field] = imu[sensor + '_noise_density'] * .002
            print(field, imu[field], flush=True)
    return calibration


track['setup'].__globals__['load'] = regularized
for path in sys.argv[1:]:
    track['replay'](Path(path), 'inertial', here / 'diagnostic_rw/inertial')
