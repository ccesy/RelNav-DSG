"""Go2 fixed-input stereo/IMU regression. Only this scoring step reads ground truth."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from score import CASES, ROOT, assessment, frames, load_case, quality, write_csv, _sample


def motion(poses):
    dt = np.diff(poses[:, 0])
    distance = np.linalg.norm(np.diff(poses[:, 1:4], axis=0), axis=1)
    return distance, distance / dt


def keyframes(poses):
    # Reproduce the Go2 selection before OdomCovarianceAdapter::advance.
    if not len(poses):
        return poses
    rotations = Rotation.from_quat(poses[:, 4:]).as_matrix()
    selected = [0]
    for i in range(1, len(poses)):
        k = selected[-1]
        relative = rotations[k].T @ rotations[i]
        yaw = np.arctan2(relative[1, 0], relative[0, 0])
        if np.linalg.norm(poses[i, 1:4] - poses[k, 1:4]) >= .35 or abs(yaw) >= np.deg2rad(10):
            selected.append(i)
    return poses[selected]


def score(path, stamps, truth, commands, gt, output):
    est = np.loadtxt(path, ndmin=2) if path.stat().st_size else np.empty((0, 8))
    metrics, track = assessment(truth, est)
    metrics['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    if len(est) < 2:
        return metrics
    valid, sampled = _sample(est, stamps)
    metrics.update(first_pose_s=est[0, 0], unpaired_frames=len(stamps)-valid.sum(),
                   max_odom_gap_s=np.diff(est[:, 0]).max())
    if track is not None:
        np.savetxt(output.with_suffix('.csv'), track, delimiter=',', fmt='%.9f', comments='',
                   header='elapsed_s,gx,gy,gz,x,y,z,error_m,yaw_error_deg')

    # Keep per-frame apparent speed separate from actual keyframe selection.
    for label, poses in [('frame', sampled), ('key', keyframes(sampled))]:
        distance, speed = motion(poses)
        jumps = np.flatnonzero(speed > 1.8)
        metrics.update({label + '_poses': len(poses), label + '_jumps': len(jumps),
                        label + '_max_mps': max(speed, default=None),
                        label + '_max_step_m': max(distance, default=None)})
        if not len(jumps):
            continue
        i = jumps[0]
        times = poses[i:i+2, 0]
        ok, actual = _sample(gt, times)
        metrics[label + '_first_jump_s'] = times[1]
        metrics[label + '_first_speed_mps'] = speed[i]
        if ok.all():
            metrics[label + '_gt_mps'] = motion(actual)[1][0]
        cmd = np.searchsorted(commands[:, 0], times[1], side='right') - 1
        if cmd >= 0:
            metrics[label + '_command_mps'] = commands[cmd, 1]
            metrics[label + '_command_rad_s'] = commands[cmd, 2]
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--data', type=Path, default=ROOT/'new-data')
    args = parser.parse_args()
    tracks = args.output / 'tracks'
    tracks.mkdir(exist_ok=True)
    scores, inputs = [], []
    for case in CASES:
        source, meta, stamps, gt = load_case(case, data_dir=args.data)
        truth = frames(meta, stamps, gt)
        commands = np.loadtxt(source/'commands.txt', ndmin=2)
        inputs.append(quality(source, meta, stamps, gt, truth, image_size=(640, 480)))
        paths = [('recorded', 1, source/'raw_vio.txt'),
                 ('stereo', 1, args.output/'cuv/stereo'/f'{source.name}.tum')]
        for mode in ('velocity', 'detect'):
            repeats = 3 if case in ('long', 'texture', 'speed20', 'rectangle') else 1
            for rep in range(1, repeats+1):
                paths.append((mode, rep, args.output/mode/str(rep)/source.name/'raw_vio.txt'))
        for mode, rep, path in paths:
            row = score(path, stamps, truth, commands, gt, tracks/f'{case}-{mode}-{rep}')
            if mode in ('velocity', 'detect'):
                log = np.genfromtxt(path.parent/'tracking.csv', delimiter=',', names=True)
                np.testing.assert_array_equal(log['t'], stamps)
                row.update(zupt=int(np.nansum(log['zupt'])), processed=int(log['processed'].sum()))
                cov = np.fromfile(path.parent/'raw_vio_cov.bin', dtype=np.float64).reshape(-1, 22)
                np.testing.assert_array_equal(cov[:, 0], np.loadtxt(path, usecols=0, ndmin=1))
                if not np.isfinite(cov).all():
                    raise ValueError(f'Non-finite covariance in {path.parent}')
            scores.append(dict(case=case, mode=mode, repeat=rep, **row))
    write_csv(args.output/'inputs.csv', inputs)
    write_csv(args.output/'frontends.csv', scores)
    for row in scores:
        print(row['case'], row['mode'], row['repeat'], 'coverage', row['coverage_pct'],
              'end_m', row.get('end_m'), 'key_jumps', row.get('key_jumps'), row.get('key_first_jump_s'))


if __name__ == '__main__':
    main()
