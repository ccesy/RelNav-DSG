"""Score synchronized VIO trials and preserve the matching trajectory pairs."""
from pathlib import Path
import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation

from vio_metrics import evaluate


def yaw(a):
    f = Rotation.from_quat(a[:, 4:]).as_matrix()[:, :, 0]
    return np.rad2deg(np.unwrap(np.arctan2(f[:, 1], f[:, 0])))


def score(folder):
    run = json.loads((folder / 'run.json').read_text())
    case = run['case']
    stats = dict(case=case, repeat=run['repeat'], reason=run['reason'], valid=False)
    if run['start'] is not None:
        gt = np.loadtxt(folder / 'raw_gt.txt', ndmin=2)
        vio = np.loadtxt(folder / 'raw_vio.txt', ndmin=2)
        gt = gt[(gt[:, 0] >= run['start']-1e-7) & (gt[:, 0] <= run['finish']+1e-7)]
        result, truth, aligned = evaluate(gt, vio)
        stats.update(result)
        np.savetxt(folder / 'truth.tum',truth,fmt='%.9f')
        np.savetxt(folder / 'vio_aligned.tum',aligned,fmt='%.9f')
        delta = aligned[:,1:4]-truth[:,1:4]
        norm = np.linalg.norm(delta,axis=1)
        gt_yaw, vio_yaw = yaw(truth), yaw(aligned)
        np.savetxt(folder / 'errors.csv', np.column_stack((truth[:,0]-truth[0,0],delta,norm,vio_yaw-gt_yaw)),
                   header='seconds,dx_m,dy_m,dz_m,position_error_m,unwrapped_yaw_error_deg',
                   delimiter=',',comments='',fmt='%.7f')
        dist = lambda a: float(np.linalg.norm(a[-1,1:3]-a[0,1:3]))
        straight = case in ('long','straight','texture','white') or case.startswith('speed')
        turning = case in ('turn','rectangle')
        d = dist(truth); e = dist(aligned)
        t = gt[:,0]
        active = gt[t <= run['stop']+1e-7]
        duration = run['stop']-run['start']
        span = np.linalg.norm(truth[:,1:3]-truth[0,1:3],axis=1)
        features = np.loadtxt(folder/'features.txt',ndmin=2) if (folder/'features.txt').stat().st_size else None
        if features is not None:
            features=features[(features[:,0]>=run['start']) & (features[:,0]<=run['stop'])]
        # Post-hoc flag, never an exclusion. A route can complete after VIO has diverged.
        elapsed=truth[:,0]-truth[0,0]
        severe=None
        first=None
        for i,error in enumerate(norm):
            if error<=5 or (i and elapsed[i]-elapsed[i-1]>.1):
                first=None
            elif first is None:
                first=i
            elif elapsed[i]-elapsed[first]>=1:
                severe=float(elapsed[first])
                break
        stats.update(
            sustained_5m=severe is not None, first_5m_s=severe,
            max_relative_yaw_deg=float(np.abs(vio_yaw-gt_yaw).max()),
            vertical_rmse_m=float(np.sqrt(np.mean(delta[:,2]**2))),
            horizontal_rmse_m=float(np.sqrt(np.mean(np.sum(delta[:,:2]**2,axis=1)))),
            coverage_pct=100*len(truth)/len(gt), max_gap_s=float(np.diff(truth[:,0]).max()),
            max_error_m=float(norm.max()), p95_error_m=float(np.percentile(norm,95)),
            gt_displacement_m=d, gt_closure_m=d, vio_closure_m=e,
            scale_error_pct=(e/d-1)*100 if straight and d>0.1 else None,
            gt_turn_deg=float(gt_yaw[-1]-gt_yaw[0]), vio_turn_deg=float(vio_yaw[-1]-vio_yaw[0]),
            turn_error_deg=float(vio_yaw[-1]-gt_yaw[-1]),
            max_gt_radius_m=float(span.max()), max_vio_radius_m=float(np.linalg.norm(aligned[:,1:3]-aligned[0,1:3],axis=1).max()),
            max_lateral_m=float(abs(gt[:,2]-gt[0,2]).max()) if straight else None,
            speed_actual_mps=dist(active)/duration if straight and duration>0 else None,
            speed_set_mps=run['speed'] if straight else None,
            feature_median=float(np.median(features[:,1])) if features is not None and len(features) else None,
            feature_frames=len(features) if features is not None else 0,
            duration_command_s=duration,
            gt_min_z_m=float(gt[:,3].min()),gt_max_z_m=float(gt[:,3].max()),
            drift_pct=float(norm[-1]/d*100) if straight and d>.1 else None,
        )
        problems=[run['reason']] if run['reason'] else []
        # Only check acquisition and route completion, never exclude large VIO errors.
        if stats['coverage_pct'] < 98:problems.append('coverage below 98%')
        if case=='static' and (duration < 59.99 or span.max()>.1):problems.append('not stationary for 60s')
        if case=='turn' and abs(stats['gt_turn_deg']-360)>10:problems.append('turn outside 360±10 deg')
        if case=='rectangle' and (d>.35 or abs(stats['gt_turn_deg']+360)>15):problems.append('rectangle not closed')
        if straight and case!='long' and abs(d-10)>.35:problems.append('not 10±0.35m')
        if case=='long' and not 50<=d<=100:problems.append('not 50–100m')
        stats.update(valid=not problems, reason='; '.join(problems))
    (folder/'metrics.json').write_text(json.dumps(stats,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
    print(folder.name,stats['valid'],stats['reason'],{k:round(stats[k],4) for k in
        ('duration_s','gt_displacement_m','ate_rmse_m','endpoint_error_m','gt_turn_deg','feature_median') if stats.get(k) is not None})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch',type=Path)
    args=parser.parse_args()
    for folder in sorted(args.batch.glob('*-[0-9]*')):
        case, _, repeat = folder.name.rpartition('-')
        if not folder.is_dir() or not repeat.isdigit():
            continue
        try:
            score(folder)
        except (OSError, ValueError, KeyError) as exc:
            failure = dict(case=case, repeat=int(repeat), valid=False, reason=str(exc))
            (folder/'metrics.json').write_text(json.dumps(failure, ensure_ascii=False)+'\n')
            print(folder.name, 'invalid acquisition', exc)
