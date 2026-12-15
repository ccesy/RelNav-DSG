"""Go2 odometry and route association scoring. Ground truth is read only here and by the driver."""
from pathlib import Path
import csv, json, sys
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'RelNav-DSG/tools'))
from vio_metrics import _sample, _poses, _yaw
CASES='static straight turn rectangle long texture speed20 speed35 speed60'.split()
METHODS={'OpenVINS':'data/{}/raw_vio.txt','RTAB':'rtab/results/{}.tum',
         'RTABflow':'rtab/flow/results/{}.tum','cuStereo':'cuv/results/stereo/{}.tum','cuIMU':'cuv/results/inertial/{}.tum'}
OUT=ROOT/'results'
SLAM=ROOT/'slam_640x480_30fps'

def write_csv(path,records):
    if not records: return
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=dict.fromkeys(k for r in records for k in r))
        w.writeheader()
        for r in records:
            w.writerow({k:round(float(v),7) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})

def load_case(case,rep=1,*,data_dir=ROOT/'data'):
    d=data_dir/f'{case}-{rep}'
    meta=json.loads((d/'run.json').read_text())
    assert (d/'DONE').exists() and not meta['reason']
    ts=np.loadtxt(d/'frames.txt')
    gt=_poses(np.loadtxt(d/'raw_gt.txt'))
    assert np.all(np.diff(ts)>0)
    return d,meta,ts,gt

def frames(meta,ts,gt):
    a=meta['start']
    b=a+60 if meta['case']=='static' else meta['finish']
    i,j=[np.argmin(abs(ts-v)) for v in (a,b)]
    t=ts[i:j+1]
    ok,truth=_sample(gt,t)
    assert ok.all(), 'missing ground truth'
    return truth

def dxy(a):
    return np.linalg.norm(a[-1,1:3]-a[0,1:3])

def degrees(a):
    return np.degrees(np.unwrap(_yaw(Rotation.from_quat(a[:,4:]))))

def assessment(truth,est):
    t=truth[:,0]
    # No interpolating low-rate camera output across missing frames.
    if len(est)>=2:
        valid,e=_sample(_poses(est),t)
    else:
        valid=np.zeros(len(t),dtype=bool)
        e=np.empty((0,8))
    g=truth[valid]
    gaps=np.diff(np.r_[t[0],g[:,0],t[-1]])
    bad=np.diff(np.r_[0,(~valid).astype(int),0])
    runs=np.flatnonzero(bad==-1)-np.flatnonzero(bad==1)
    complete=bool(valid[0] and valid[-1])
    r=dict(samples=len(t),valid=len(e),coverage_pct=100*valid.mean(),both_ends=int(complete),
           max_gap_s=gaps.max(),lost_bursts=len(runs),worst_missing_frames=max(runs,default=0),
           gt_net_m=dxy(truth),gt_turn_deg=degrees(truth)[-1]-degrees(truth)[0])
    if len(e)<2:return r,None
    rz=Rotation.from_euler('z',degrees(g[:2])[0]-degrees(e[:2])[0],degrees=True)
    e[:,1:4]=rz.apply(e[:,1:4]-e[0,1:4])+g[0,1:4]
    e[:,4:]=(rz*Rotation.from_quat(e[:,4:])).as_quat()
    err=np.linalg.norm(e[:,1:4]-g[:,1:4],axis=1)
    dyaw=degrees(e)-degrees(g)
    over=err>5
    spans=np.split(g[:,0][over],np.where(np.diff(g[:,0][over])>.1)[0]+1)
    filt=[s for s in spans if len(s) and s[-1]-s[0]>=1]
    r.update(first_s=g[0,0]-t[0],last_s=g[-1,0]-t[0],ate_m=np.sqrt(np.mean(err**2)),
             p95_m=np.percentile(err,95),max_error_m=err.max(),last_valid_error_m=err[-1],
             sustained_5m=int(bool(filt)),first_sustained_s=filt[0][0]-t[0] if filt else None)
    if complete:
        r.update(end_m=err[-1],end_xy_m=np.linalg.norm(e[-1,1:3]-g[-1,1:3]),
                 est_net_m=dxy(e),scale_pct=100*(dxy(e)/dxy(g)-1) if dxy(g)>1 else None,
                 yaw_delta_error_deg=dyaw[-1]-dyaw[0],yaw_end_error_deg=abs((dyaw[-1]+180)%360-180))
    return r,np.column_stack([g[:,0]-t[0],g[:,1:4],e[:,1:4],err,dyaw])

def quality(d,meta,ts,gt,truth,*,image_size=(424,240)):
    case=meta['case']
    imu=np.loadtxt(d/'imu.txt')
    info=meta['capture']
    width,height=image_size
    for f,n in [('left',1),('right',1),('rgb',3),('depth',4)]:
        assert (d/(f+'.bin')).stat().st_size==len(ts)*width*height*n
    assert np.all(np.diff(imu[:,0])>0)
    features=np.loadtxt(d/'features.txt')
    mask=(features[:,0]>=meta['start']) & (features[:,0]<=meta['stop'])
    a,b=round(meta['start'],9),round(meta['stop'],9)
    valid,move=_sample(gt,np.array([a,b]))
    assert valid.all()
    return dict(case=case,frames=len(ts),camera_skew_s=info['max_skew'],max_frame_gap_s=np.diff(ts).max(),
                imu_samples=len(imu),imu_max_gap_s=np.diff(imu[:,0]).max(),imu_missing=int(round((imu[-1,0]-imu[0,0])/.002))+1-len(imu),
                fast_median=np.median(features[mask,1]),duration_s=truth[-1,0]-truth[0,0],
                command_duration_s=b-a,nominal_mps=meta['speed'] if case not in ['static','turn'] else 0,
                actual_mps=dxy(move)/(b-a) if dxy(move)>1 else None,gt_net_m=dxy(truth),
                gt_path_xy_m=np.linalg.norm(np.diff(truth[:,1:3],axis=0),axis=1).sum(),
                gt_yaw_delta_deg=degrees(truth)[-1]-degrees(truth)[0])

def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'tracks').mkdir(exist_ok=True)
    rows=[];data=[]
    for case in CASES:
        if not (ROOT/'data'/f'{case}-1'/'DONE').exists():continue
        d,meta,ts,gt=load_case(case)
        truth=frames(meta,ts,gt)
        data.append(quality(d,meta,ts,gt,truth))
        for name,pattern in METHODS.items():
            p=ROOT/pattern.format(case+'-1')
            if not p.exists():continue
            est=np.loadtxt(p,ndmin=2) if p.stat().st_size else []
            result,track=assessment(truth,est)
            rows.append(dict(case=case,method=name,**result))
            if track is not None:
                np.savetxt(OUT/'tracks'/f'{case}-{name}.csv',track,fmt='%.8f',delimiter=',',comments='',
                    header='t,gx,gy,gz,x,y,z,error_m,yaw_error_deg')
    write_csv(OUT/'odometry.csv',rows)
    write_csv(OUT/'inputs.csv',data)
    for r in rows:
        print('{case:10s} {method:10s} {coverage_pct:5.1f}% gap {max_gap_s:.2f}'.format(**r), ' '.join(f'{k}={r[k]:.3f}' for k in ['ate_m','end_m','scale_pct','yaw_delta_error_deg'] if r.get(k) is not None))

if __name__=='__main__':main()
