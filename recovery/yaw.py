"""Offline yaw audit for the fixed route. Does not load ROS or feed an estimator."""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

run = Path(__file__).resolve().parents[1] / '.local/run'
out = run.parent / 'proof'


def series(name):
    return np.loadtxt(run / (name + '.csv'), delimiter=',', skiprows=1)


def heading(q):
    r = Rotation.from_quat(q).as_matrix()
    return np.degrees(np.unwrap(np.arctan2(r[:, 1, 0], r[:, 0, 0])))


def fnv(rows):
    h = 14695981039346656037
    for byte in rows.astype('<f8').tobytes():
        h = ((h ^ byte) * 1099511628211) & (2**64 - 1)
    return f'{h:016x}'


def read_trace():
    text = (run / 'estimator.log').read_text()
    samples = []
    for t, w, a in re.findall(r'\[vio consume imu\] stamp=([\d.]+) w=([-.\de+,]+) a=([-.\de+,]+)', text):
        sec, ns = map(int, t.split('.'))
        samples.append([sec + ns * 1e-9, *map(float, (w + ',' + a).split(','))])
    imu = np.array(samples)
    observed = series('imu')
    np.testing.assert_array_equal(np.rint(imu[:, 0]*1e9), observed[:, 0])
    np.testing.assert_array_equal(imu[:, 1:], observed[:, 2:])
    np.testing.assert_array_equal(series('eye1')[:, 0], series('eye2')[:, 0])
    for eye in (0, 1):
        ts = re.findall(r'\[vio consume image\] stamp=([\d.]+) camera=' + str(eye), text)
        np.testing.assert_array_equal(np.rint(np.array(ts, float)*1e9), series('eye1')[:, 0])
    windows = {}
    pattern = r'consumer=propagate requested=([\d.]+),([\d.]+) count=(\d+) selected=\S+ hash=(\w+)'
    for a, b, n, h in re.findall(pattern, text):
        i = np.searchsorted(imu[:, 0], float(a))
        rows = imu[i:i+int(n)]
        if fnv(rows) != h or rows[0, 0] != float(a) or rows[-1, 0] != float(b):
            raise ValueError(f'Unmatched propagation at {b}')
        windows[round(float(b), 6)] = rows
    bias = {float(t): np.fromstring(bg, sep=',') for t, bg in
            re.findall(r'\[zupt state\] phase=before stamp=([\d.]+).*? bg=(\S+)', text)}
    support = defaultdict(Counter)
    for line in text.splitlines():
        if '[vio consume image]' in line:
            stamp = float(re.search(r'stamp=(\S+)', line)[1])
        elif '[stereo geometry]' in line:
            t, pairs, rejected, calibrated = re.search(
                r'stamp=(\S+) pairs=(\d+) rejected=(\d+) calibrated=(\d+)', line).groups()
            if calibrated != '1':
                raise ValueError('Unexpected uncalibrated geometry')
            support[float(t)]['stereo'] = int(pairs) - int(rejected)
        elif '[zupt decision]' in line:
            t, prev, accept = re.search(r'stamp=(\S+) state_stamp=(\S+) accepted=(\d)', line).groups()
            support[float(t)].update(previous=float(prev), zupt=int(accept))
        elif '[MSCKF observations]' in line:
            support[stamp]['msckf'] = int(re.search(r'accepted=(\d+)', line)[1])
        elif '[MSCKF-UP]' in line and 'update state' in line:
            support[stamp]['ms_updates'] += 1
        elif '[SLAM-UP]' in line and 'seconds to update' in line:
            support[stamp]['slam'] += int(re.search(r'\((\d+) feats', line)[1])
            support[stamp]['slam_updates'] += 1
        elif '[SLAM initialization]' in line:
            support[stamp]['init'] = int(re.search(r'initialized=(\d+)', line)[1])
    return windows, bias, support


def delta_rotation(rows, bg):
    # Propagator.cpp predict_mean_rk4, attitude component only. Tw=I, Tg=0.
    def unit(q):
        return q / np.linalg.norm(q)

    def step(q, w):
        x, y, z, s = q
        a, b, c = w
        return np.array([s*a + y*c - z*b, s*b + z*a - x*c, s*c + x*b - y*a,
                         -x*a - y*b - z*c])

    rotation = Rotation.identity()
    q = np.array([0., 0., 0., 1.])
    for first, second in zip(rows, rows[1:]):
        dt = second[0] - first[0]
        w0 = (first[1:4] - bg) * (0.5*dt)
        w1 = (second[1:4] - bg) * (0.5*dt)
        wm = (w0 + w1) / 2
        k1 = step(q, w0)
        k2 = step(unit(q + k1/2), wm)
        k3 = step(unit(q + k2/2), wm)
        k4 = step(unit(q + k3), w1)
        rotation *= Rotation.from_quat(q + (k1 + 2*k2 + 2*k3 + k4)/6)
    return rotation


def main():
    windows, bias, support = read_trace()
    state = np.loadtxt(run / 'state_estimate.txt', usecols=range(17))
    truth = series('truth')
    odom = series('odom')
    tf = series('tf')
    np.testing.assert_allclose(odom[:, [0, *range(2, 9)]], tf[:, [0, *range(2, 9)]], rtol=0, atol=1e-12)
    t, tt, ot = state[:, 0], truth[:, 0]/1e9, odom[:, 0]/1e9
    for times in (t, tt, ot):
        if np.any(np.diff(times) <= 0):
            raise ValueError('Nonmonotonic time')
    gt = heading(truth[:, 5:9])
    ref = np.interp(t, tt, gt)
    yaw = heading(state[:, 1:5])
    offset = ref[0] - yaw[0]
    yaw += offset
    err = yaw - ref
    body = state[:, 5:8] - Rotation.from_quat(state[:, 1:5]).apply([0.327, 0, 0.055])
    xy = Rotation.from_euler('z', offset, degrees=True).apply(body - body[0])[:, :2]
    target = np.column_stack([np.interp(t, tt, truth[:, i]) for i in (2, 3)])
    dp = xy - (target - target[0])
    # The high-rate pose is already base_link. Use the same fixed yaw alignment.
    pub = heading(odom[:, 5:9]) + offset
    pub -= round((pub[0] - yaw[0])/360) * 360
    pe = pub - np.interp(ot, tt, gt)
    rows = []
    for i in range(1, len(t)):
        end = t[i]
        s = support[end]
        if s['previous'] != t[i-1] or 'stereo' not in s:
            raise ValueError(f'Unpaired posterior {end}')
        turn = yaw[i] - yaw[i-1]
        actual = ref[i] - ref[i-1]
        row = dict(end_s=end, truth_deg=ref[i], aligned_deg=yaw[i], error_deg=err[i],
                   dx_error_m=dp[i, 0], dy_error_m=dp[i, 1], truth_step=actual,
                   post_step=turn, imu_step=0., imu_error=0., visual_net=0.,
                   zupt_step=0., zupt_error=0., **s)
        if s['zupt']:
            row.update(zupt_step=turn, zupt_error=turn-actual)
        else:
            block = windows[end]
            if round(block[0, 0], 6) != t[i-1]:
                raise ValueError(f'Unpaired propagation {end}')
            q = Rotation.from_quat(state[i-1, 1:5])
            pred = q * delta_rotation(block, bias[end])
            step = np.diff(heading([q.as_quat(), pred.as_quat()]))[0]
            row.update(imu_step=step, imu_error=step-actual, visual_net=turn-step)
        rows.append(row)

    with open(out / 'increments.csv', 'w') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), restval=0)
        writer.writeheader()
        writer.writerows(rows)
    physical = []
    for start, end in [(5, 10), (10, 11), (11, 18), (18, 20), (20, 24.95)]:
        mask = (tt >= start) & (tt <= end)
        delta = [np.interp(end, tt, x) - np.interp(start, tt, x) for x in [gt, *truth[:, 2:4].T]]
        physical.append(dict(interval=[start, end], yaw_deg=delta[0], xy_m=np.hypot(*delta[1:]),
                             max_speed_m_s=max(np.linalg.norm(truth[mask, 9:12], axis=1)),
                             max_omega_rad_s=max(np.linalg.norm(truth[mask, 12:15], axis=1))))
    unobserved = [x for x in rows if not any(x.get(k) for k in ('ms_updates', 'slam_updates', 'init', 'zupt'))]
    result = dict(alignment_deg=offset, verified_windows=len(windows), command_windows=physical,
                  no_update_count=len(unobserved),
                  no_update_max_residual_deg=max((abs(x['visual_net']) for x in unobserved), default=None),
                  posterior_s=[t[0], t[-1]], max_gap_odom_s=max(np.diff(ot)), segments=[])
    # Real command boundaries, plus the last regular propagation and a fixed late stop interval.
    bounds = [t[0], 10, 11, 18, max(windows), 20, 25]
    for a, b in zip(bounds, bounds[1:]):
        l, r = np.searchsorted(t, [a, b], side='right') - 1
        group = rows[l:r]
        idx = slice(l, r+1)
        j = l + np.argmax(abs(err[idx]))
        oi = (ot >= t[l]) & (ot <= t[r])
        exact = np.isin(t[idx], tt)
        matched = oi & np.isin(ot, tt)
        published = odom[oi, 2:4]
        totals = Counter()
        for row in group:
            totals.update(row)
        residual = totals['imu_error'] + totals['visual_net'] + totals['zupt_error'] - (err[r]-err[l])
        result['segments'].append(dict(
            interval=[t[l],t[r]], steps=len(group), truth_delta=ref[r]-ref[l],
            post_delta=yaw[r]-yaw[l], drift=err[r]-err[l], end_error=err[r],
            peak=[t[j],err[j]], rmse=np.sqrt(np.mean(err[idx]**2)),
            exact_truth_s=t[idx][exact].tolist(), exact_truth_errors=err[idx][exact].tolist(),
            pub_peak=max(abs(pe[oi])), pub_exact_count=int(sum(matched)), pub_exact_peak=max(abs(pe[matched])),
            pub_horizontal_m=np.linalg.norm(published[-1]-published[0]),
            imu_speed_m_s=np.linalg.norm(state[[l, r], 8:11], axis=1).tolist(),
            pub_end=pe[oi][-1], body_xy_m=np.linalg.norm(xy[r]-xy[l]),
            truth_xy_m=np.linalg.norm(target[r]-target[l]), end_xy_error_m=np.linalg.norm(dp[r]),
            min_median_pairs=[min(x['stereo'] for x in group), np.median([x['stereo'] for x in group])],
            update_frames=sum(bool(x.get('ms_updates') or x.get('slam_updates')) for x in group),
            sums={k: totals[k] for k in ('imu_step','imu_error','visual_net','zupt_step','zupt_error',
                                        'zupt','msckf','ms_updates','slam','slam_updates','init')},
            closure_deg=residual))
    (out / 'yaw.json').write_text(json.dumps(result, indent=2, default=float) + '\n')
    print('Verified propagation windows:', len(windows), 'Aligned at', t[0], 's')
    for s in result['segments']:
        print(s['interval'], *(round(s[k], 5) for k in ('truth_delta','post_delta','drift','end_error')),
              s['update_frames'], s['steps'])


if __name__ == '__main__':
    main()
