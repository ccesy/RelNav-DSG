"""Audit visual overlap and CSV status only, without trajectory ground truth."""
import argparse
import csv
from pathlib import Path
from hashlib import sha256
import numpy as np

ROOT = Path(__file__).resolve().parent

def images(case,rep):
    return np.memmap(ROOT.parent/'data'/f'{case}-{rep}'/'rgb.bin',mode='r',dtype='u1').reshape(-1,240,424,3)


def summarize(path):
    case = path.parent.name
    obs, ref = images(case,1), images(case,2)
    nodes=np.loadtxt(path.with_name('teach_indices.txt'),dtype=int,ndmin=1)
    hashes={sha256(ref[j]).digest() for j in nodes}
    with path.open() as f:
        rows=[r for r in csv.DictReader(f) if r['status']!='warmup']
    err=[]
    same=0
    for row in rows:
        im=obs[int(row['test_idx'])]
        same += sha256(im).digest() in hashes
        if row['teach_idx']:
            target=ref[int(row['teach_idx'])]
            err.append(np.abs(im.astype('i2')-target).mean())
    pose=[r for r in rows if r['pose_status']=='ok']
    valid=[r for r in rows if r['teach_idx']]
    lat=[float(r['latency_ms']) for r in rows]
    v=[float(r['v']) for r in rows if r['v']]
    w=[float(r['w']) for r in rows if r['w']]
    assert all(0<=val<=.15 for val in v) and all(abs(val)<=1 for val in w)
    assert all(int(r['teach_idx']) in nodes for r in valid)
    assert all(int(r['subgoal_idx']) in nodes for r in pose)
    assert all(float(r['x_rel'])>=0 for r in pose)
    assert all(0<=float(r['confidence'])<=1 for r in valid)
    return dict(case=case, nodes=len(nodes), unique_nodes=len(hashes), frames=len(rows),
                recognized=len(valid), lost=len(rows)-len(valid), goal=int(any(r['status']=='goal' for r in rows)),
                pose_ok=len(pose), no_pose=sum(r['pose_status']=='no_pose' for r in rows),
                pose_calls=sum(int(r['pose_calls']) for r in rows),
                cache_hits=sum(int(r.get('cache_hits') or 0) for r in rows),
                changed_subgoal=sum(r['requested_subgoal_idx']!=r['subgoal_idx'] for r in pose),
                zero_commands=sum(x==y==0 for x,y in zip(v,w)),
                mean_v=round(np.mean(v),5) if v else '',mean_abs_w=round(np.mean(np.abs(w)),5) if w else '',
                any_identical_rgb=same,median_matched_rgb_mae=round(np.median(err),4) if err else '',
                median_ms=round(np.median(lat),3), p95_ms=round(np.percentile(lat,95),3))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--vpr-only',action='store_true')
    args=p.parse_args()
    name='vpr' if args.vpr_only else 'matches'
    reports=[summarize(path) for path in sorted(ROOT.glob('*/'+name+'.csv')) if path.parent.name!='smoke']
    if not reports:
        raise SystemExit('No results to summarize')
    with (ROOT/(name+'_summary.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(reports[0]))
        writer.writeheader()
        writer.writerows(reports)
