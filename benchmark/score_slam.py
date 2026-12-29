"""Score the paired Go2 frontend and online map poses on the original camera grid."""
import argparse
import csv
from pathlib import Path
import re
import json
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from score import CASES, ROOT, SLAM, _poses, _sample, assessment, frames, load_case, quality, write_csv

OUT = SLAM
METHODS = {'OpenVINS': 'relnav', 'RTAB': 'rtab/default', 'RTABflow': 'rtab/flow',
           'cuStereo': 'cuv/stereo', 'cuIMU': 'cuv/inertial'}


def localization_errors(localized, keyframes, odometry, truth):
    """Split same-route base XY errors at [time_s, x_map, y_map] observations.

    Use the map builder's keyframe correction interpolation, never extrapolate
    beyond the keyframes and anchor GT once at the first common odometry time.
    """
    keyframes, odometry, truth = map(_poses, (keyframes, odometry, truth))
    times = keyframes[:, 0]
    valid, raw = _sample(odometry, times)
    if not valid.all():
        raise ValueError('Missing odometry at map keyframe timestamps')
    correction = Rotation.from_quat(keyframes[:, 4:]) * Rotation.from_quat(raw[:, 4:]).inv()
    offset = keyframes[:, 1:4] - correction.apply(raw[:, 1:4])
    common, gt = _sample(truth, odometry[:, 0])
    origin = odometry[common][0]
    rotation = correction[0] * Rotation.from_quat(origin[4:]) * Rotation.from_quat(gt[0, 4:]).inv()
    translation = correction[0].apply(origin[1:4]) + offset[0] - rotation.apply(gt[0, 1:4])

    localized = np.asarray(localized, dtype=float).reshape(-1, 3)
    localized = localized[(localized[:, 0] >= times[0]) & (localized[:, 0] <= times[-1])]
    valid, odom = _sample(odometry, localized[:, 0])
    matched, gt = _sample(truth, odom[:, 0])
    if not len(gt):
        return []
    t = gt[:, 0]
    positions = odom[matched, 1:4]
    truth_xy = (rotation.apply(gt[:, 1:4]) + translation)[:, :2]
    unoptimized = (correction[0].apply(positions) + offset[0])[:, :2]
    mapped = Slerp(times, correction)(t).apply(positions)
    mapped += np.column_stack([np.interp(t, times, axis) for axis in offset.T])
    # A second estimate transports the nearest keyframe by relative odometry alone.
    nearest = np.abs(times[:, None] - t).argmin(axis=0)
    propagated = correction[nearest].apply(positions) + offset[nearest]
    rows = []
    for stamp, xy, ref, near, anchor, target, vio in zip(
            t, localized[valid][matched, 1:], mapped[:, :2], propagated[:, :2],
            times[nearest], truth_xy, unoptimized):
        loc, deformation, total = xy - ref, ref - target, xy - target
        # Signed projections add even when the two error vectors oppose each other.
        squared = total @ total
        rows.append(dict(time_s=stamp, nearest_keyframe_s=anchor,
                         loc_nearest_m=np.linalg.norm(xy - near),
                         vio_gt_m=np.linalg.norm(vio - target), pgo_shift_m=np.linalg.norm(ref - vio),
                         loc_map_m=np.linalg.norm(loc), map_gt_m=np.linalg.norm(deformation),
                         loc_gt_m=np.linalg.norm(total), loc_dx_m=loc[0], loc_dy_m=loc[1],
                         map_dx_m=deformation[0], map_dy_m=deformation[1],
                         loc_share_pct=100 * (loc @ total) / squared if squared else None,
                         map_share_pct=100 * (deformation @ total) / squared if squared else None))
    return rows


def vio_continuity(source):
    vio = np.loadtxt(source / 'raw_vio.txt', ndmin=2) if (source / 'raw_vio.txt').stat().st_size else np.empty((0, 8))
    if len(vio) < 2:
        return dict(vio_missing_samples=0, max_vio_gap_s=None)
    dt = np.diff(vio[:, 0])
    missing = max(0, int(round((vio[-1, 0] - vio[0, 0]) / 0.002)) + 1 - len(vio))
    return dict(vio_missing_samples=missing, max_vio_gap_s=float(dt.max()))


def graph_stats(case, folder, rtab, output, source):
    if folder.parent.name == 'rtab':
        record = rtab[case, folder.name]
        return dict(nodes=record['nodes'], grid_nodes=record['grid_nodes'],
                    loops=record['global_edges'], proximity_edges=record['spatial_edges'],
                    optimization_frames=record['optimizer_frames'])
    stats = json.loads((folder / f'{case}-1.json').read_text())
    if folder.name == 'relnav':
        tf = np.loadtxt(folder / f'{case}-1.tf.txt', ndmin=2)
        tf_dt = np.diff(tf[:, 0])
        assert len(tf) == stats['map_tf'] and np.all(tf_dt >= 0)
        odometry = Path(stats.get('odometry', source / 'raw_vio.txt'))
        if odometry.suffix == '.tum':
            # cuVSLAM emits one observation per stereo pair, not at IMU frequency.
            times = np.loadtxt(odometry, usecols=0, ndmin=1)
            stamps = np.loadtxt(source / 'frames.txt', ndmin=1)
            stats['vio_missing_samples'] = int(np.count_nonzero(~np.isin(stamps, times)))
        elif 'vio_missing_samples' not in stats or 'max_vio_gap_s' not in stats:
            stats.update(vio_continuity(source))
        backend = output / 'logs' / f'{case}-1' / 'backend'
        if 'loop_residuals_m' in stats:
            with (backend / 'dsg.json').open() as f:
                nodes = json.load(f)['nodes']
            log = (folder / f'{case}-1.log').read_text()
            solves = [float(t) for t in re.findall(r'PGO nodes=\d+ solve_ms=([0-9.]+)', log)]
            extra = dict(saved_poses=sum(n['attributes']['type'] == 'AgentNodeAttributes' for n in nodes),
                         degraded=stats['degraded'], full_updates=stats['full_updates'],
                         odom_covariance_replayed=int(bool(stats.get('odom_covariance_replayed', False))),
                         max_tf_arrival_s=stats.get('max_tf_arrival_s'),
                         pgo_solves=len(solves), pgo_p99_ms=np.percentile(solves, 99) if solves else None,
                         keyframe_span_m=stats['keyframe_span_m'],
                         max_loop_residual_m=max(stats['loop_residuals_m'], default=None))
        else:
            with (backend / 'pgmo/dsg_pgmo_status.csv').open() as f:
                saved = list(csv.DictReader(f))[-1]
            extra = dict(saved_poses=saved['trajectory_len'], pgmo_loop_factors=saved['total_lc'])
        with (backend / 'mesh.ply').open('rb') as f:
            mesh = {}
            for line in f:
                if line.strip() == b'end_header':
                    break
                if line.startswith(b'element '):
                    _, kind, count = line.split()
                    mesh[kind] = int(count)
        # Static sequences may never produce the second keyframe needed for a graph.
        max_stamp_gap = float(tf_dt.max())
        return dict(nodes=stats.get('nodes', 0), loops=stats.get('loops', 0),
                    rgbd_verified=len(stats['verified_pairs']), rejected=stats.get('rejected', 0),
                    **extra,
                    mesh_vertices=mesh[b'vertex'], mesh_faces=mesh[b'face'],
                    map_tf=len(tf), label_images=stats['labels'],
                    max_tf_stamp_gap_s=max_stamp_gap, max_tf_interval_s=max_stamp_gap,
                    repeat_tf_stamps=int(np.sum(tf_dt == 0)),
                    vio_missing_samples=stats['vio_missing_samples'], max_vio_gap_s=stats['max_vio_gap_s'],
                    velocity_jump_count=len(stats.get('velocity_jump_ns', [])),
                    tail_after_last_keyframe=stats.get('tail_after_last_keyframe'),
                    last_tf_s=tf[-1, 0],
                    max_map_translation_m=np.linalg.norm(tf[:, 1:4], axis=1).max())
    return dict(nodes=stats['graph_nodes'], loops=stats['loop_closures'],
                landmarks=stats['map_landmarks'], optimization_frames=len(stats['reported_pgo_ns']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'new-data')
    parser.add_argument('--relnav-only', action='store_true')
    parser.add_argument('--cases', nargs='+', choices=CASES, default=CASES)
    args = parser.parse_args()
    output = args.output_dir
    methods = {'OpenVINS': 'relnav'} if args.relnav_only else METHODS
    rtab = {}
    if not args.relnav_only:
        with (output / 'rtab/maps.csv').open() as f:
            rtab = {(r['case'], r['mode']): r for r in csv.DictReader(f)}
    tracks = output / 'tracks'
    tracks.mkdir(exist_ok=True)
    metrics, inputs = [], []
    for case in args.cases:
        source, meta, ts, gt = load_case(case, data_dir=args.data_dir)
        truth = frames(meta, ts, gt)
        stats = json.loads((output / 'relnav' / f'{case}-1.json').read_text())
        size = (stats.get('width', 640), stats.get('height', 480))
        inputs.append(quality(source, meta, ts, gt, truth, image_size=size))
        for method, subdir in methods.items():
            folder = output / subdir
            if subdir == 'relnav':
                odom = Path(stats.get('odometry', source / 'raw_vio.txt'))
                if odom.suffix == '.tum':
                    method = 'ReLNav-cuStereo'
            else:
                odom = folder / f'{case}-1.odom.tum'
            for stage, path in [('odom', odom), ('slam', folder / f'{case}-1.tum')]:
                poses = np.loadtxt(path, ndmin=2) if path.stat().st_size else []
                if len(poses) and path.suffix == '.tum':
                    assert np.isin(poses[:, 0], ts).all(), path
                    np.testing.assert_allclose(np.linalg.norm(poses[:, 4:], axis=1), 1, atol=1e-7)
                result, track = assessment(truth, poses)
                if stage == 'slam':
                    result.update(graph_stats(case, folder, rtab, output, source))
                metrics.append(dict(case=case, method=method, stage=stage, **result))
                if track is not None:
                    np.savetxt(tracks / f'{case}-{method}-{stage}.csv', track, fmt='%.8f',
                               delimiter=',', comments='', header='t,gx,gy,gz,x,y,z,error_m,yaw_error_deg')
    write_csv(output / 'metrics.csv', metrics)
    write_csv(output / 'inputs.csv', inputs)


if __name__ == '__main__':
    main()
