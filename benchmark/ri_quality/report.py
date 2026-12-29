"""对真实输出的地图、位姿和固定间距 PCT 查询离线计分。"""
import argparse,csv,hashlib,json,shutil,subprocess
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties

SCENES={'apartment_1':'公寓','van-gogh-room':'梵高房间','skokloster-castle':'城堡'}
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'


def read(f):
    return json.loads(f.read_text())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def positions(gt,origin):
    return Rotation.from_quat(origin[4:]).inv().apply(gt[:,1:4]-origin[1:4])


def metric(pred,gt):
    # 匹配真实相机时间戳，不补帧，不做 ICP、Sim(3) 或全轨迹最优对齐。
    index={round(t*1e9):i for i,t in enumerate(gt[:,0])}
    target=gt[[index[round(t*1e9)] for t in pred[:,0]]]
    xyz=positions(target,gt[0])
    errors=np.linalg.norm(pred[:,1:4]-xyz,axis=1)
    rot=Rotation.from_quat(gt[0,4:]).inv()*Rotation.from_quat(target[:,4:])
    angle=np.degrees((rot.inv()*Rotation.from_quat(pred[:,4:])).magnitude())
    return xyz,errors,angle


def segments(src,origin):
    gt=np.loadtxt(src/'raw_gt.txt')
    xyz=positions(gt,origin)
    length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    # 闭环每隔约 1 m 取一点，并查询相邻两点间的足迹支撑和路径连通性。
    times=np.linspace(0,length[-1],round(length[-1])+1)
    return np.column_stack([np.interp(times,length,a) for a in xyz.T])


def pct(root,scene,origin,version):
    data=[]
    for rep in [1,2]:
        pts=segments(root/'data'/f'{scene}-{rep}',origin)
        queries=''.join(' '.join(map(str,row))+'\n' for row in np.column_stack((pts[:-1],pts[1:])))
        res=subprocess.run([root/'probe_pct',version/'tomogram.f32le'],text=True,capture_output=True,check=True,input=queries)
        checks=np.loadtxt(res.stdout.splitlines(),dtype=int)
        assert len(checks)==len(pts)-1
        for i,(start,end,ok,n,center) in enumerate(checks):
            data.append(dict(scene=scene,route=rep,segment=i,x0=pts[i,0],y0=pts[i,1],x1=pts[i+1,0],y1=pts[i+1,1],
                             start_supported=start,end_supported=end,success=ok,waypoints=n,start_center_only=center))
    return data


def main(root,dest):
    dest.mkdir(parents=True,exist_ok=True)
    records,queries=[],[]
    fontManager.addfont(FONT)
    plt.rcParams.update({'font.family':FontProperties(fname=FONT).get_name(),'axes.unicode_minus':False,'font.size':10,
                         'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#cbd5da','axes.labelcolor':'#475569',
                         'text.color':'#122e40','xtick.color':'#476174','ytick.color':'#476174'})
    fig,ax=plt.subplots(3,3,figsize=(14,10),gridspec_kw={'height_ratios':[1.15,.85,1]})
    for j,(scene,label) in enumerate(SCENES.items()):
        seq=scene+'-1'
        src=root/'data'/seq
        gt=np.loadtxt(src/'raw_gt.txt')
        meta=read(src/'run.json')
        out=root/'output'/seq
        stats=read(out/'stats.json')
        version=out/'maps/versions/F1_v1'
        places=read(version/'places_summary.json')
        manifest=read(version/'manifest.json')
        assert stats['rebuild']['success'] and stats['publish']['success']
        for k,v in manifest['files'].items():
            assert sha(version/k)==v['sha256']
        np.testing.assert_allclose(np.reshape(manifest['calibration']['T_base_camera'],(3,4)),np.loadtxt(root/'extrinsics.txt')[:3],atol=1.e-7)
        raw,opt,odom=[np.loadtxt(out/f'{key}.tum') for key in ('raw','pgo','odom')]
        assert np.array_equal(raw[:,0],opt[:,0]) and len(opt)==stats['keyframes']==places['keyframes']
        ref,err,_=metric(raw,gt)
        _,adjusted,angle=metric(opt,gt)
        route,full,_=metric(odom,gt)
        scores=root/'scores'
        geo=read(scores/(scene+'.surface.json'))
        assert sha(out/'backend/mesh.ply')==geo['mesh_sha256']
        ctrl=read(root.parent/'pose_control/scores'/(scene+'.surface.json'))
        repeat=root.parent/'repeat'
        repeated=read(repeat/'scores'/(scene+'.surface.json'))
        breakdown=read(scores/(scene+'.breakdown.json'))
        checks=pct(root,scene,gt[0],version)
        queries+=checks
        def rms(x):return float(np.sqrt(np.mean(x*x)))
        record=dict(scene=scene,length_m=meta['length_m'],frames=len(gt),tracked=len(odom),raw_ate_all_m=rms(full),
                    keyframes=len(opt),raw_ate_kf_m=rms(err),pgo_ate_kf_m=rms(adjusted),pgo_p95_m=np.percentile(adjusted,95),
                    pgo_height_rmse_m=rms(opt[:,3]-ref[:,2]),pgo_rot_rmse_deg=rms(angle),loops=stats['loops'],rejected=stats['rejected'],
                    places=places['places'],from_start=places['from_start'],checked_anchor_pct=places['checked_anchor_pct'],
                    **{k:geo[k] for k in ('accuracy_mean_m','completeness_mean_m','chamfer_l1_m','precision_5cm','recall_5cm',
                    'f1_5cm','f1_10cm','holdout_frames','holdout_valid','holdout_coverage','holdout_mae_m','holdout_p95_m',
                    'holdout_within_5cm','holdout_within_10cm','holdout_near_error_gt_10cm','holdout_far_error_gt_10cm')},
                    gt_pose_f1_5cm=ctrl['f1_5cm'],gt_pose_holdout_5cm=ctrl['holdout_within_5cm'],
                    radial_f1_5cm=breakdown['radial']['f1_5cm'],repeat_f1_5cm=repeated['f1_5cm'],
                    repeat_mesh_equal=repeated['mesh_sha256']==geo['mesh_sha256'],
                    repeat_trajectory_equal=all(sha(out/file)==sha(repeat/'output'/seq/file) for file in ('odom.tum','pgo.tum')))
        for rep in [1,2]:
            group=[x for x in checks if x['route']==rep]
            record[f'pct_{rep}_pass']=sum(x['success'] for x in group)
            record[f'pct_{rep}_n']=len(group)
        records.append(record)
        print(scene,'RMSE',rms(err),rms(adjusted),'repeat',record['repeat_mesh_equal'],record['repeat_trajectory_equal'],
              'PCT',[(record[f'pct_{i}_pass'],record[f'pct_{i}_n']) for i in [1,2]])
        # 只归档小型证据，图像流及可复用地图包留在工作目录。
        folder=dest/scene
        folder.mkdir(exist_ok=True)
        for f in [out/'stats.json',out/'backend/mesh.ply',version/'places_summary.json',version/'manifest.json',
                  out/'raw.tum',out/'pgo.tum',out/'odom.tum',*scores.glob(scene+'.*')]:
            shutil.copyfile(f,folder/f.name)
        for tag,group_root in [('control',root.parent/'pose_control'),('repeat',repeat)]:
            shutil.copyfile(group_root/'scores'/(scene+'.surface.json'),folder/(tag+'.json'))
        shutil.copyfile(repeat/'output'/seq/'stats.json',folder/'repeat_stats.json')
        shutil.copyfile(version/'tomogram.f32le',folder/'tomogram.f32le')
        for rep in (1,2):
            for file in ('raw_gt.txt','run.json'):
                shutil.copyfile(root/'data'/f'{scene}-{rep}'/file,folder/f'{rep}_{file}')
        write_csv(folder/'keyframe_errors.csv',[dict(t=t,x=x,y=y,z=z,raw_m=e,pgo_m=p,rotation_deg=a)
            for t,(x,y,z),e,p,a in zip(opt[:,0],ref,err,adjusted,angle)])
        a=ax[0,j]
        a.set_title(label+'   /   %.2f m'%meta['length_m'],loc='left',size=14,pad=10)
        a.plot(route[:,0],route[:,1],color='#24394f',lw=3,label='真值')
        a.plot(odom[:,1],odom[:,2],color='#e27233',lw=1.6,label='双目里程计')
        a.plot(opt[:,1],opt[:,2],'.-',ms=4,color='#008b82',lw=1.35,label='优化关键帧')
        a.scatter(0,0,s=42,c='#24394f',edgecolors='white',zorder=8,label='起点')
        a.axis('equal')
        a.grid(alpha=.18)
        if j==0:a.set_ylabel('俯视轨迹  /  m')
        a=ax[1,j]
        a.plot(opt[:,0],err*100,color='#e27233',lw=1.8)
        a.plot(opt[:,0],adjusted*100,color='#008b82',lw=1.8)
        a.set_ylim(bottom=0);a.grid(alpha=.18)
        a.set_title('关键帧 RMSE    %.2f → %.2f cm'%(rms(err)*100,rms(adjusted)*100),loc='left',size=11)
        if j==0:a.set_ylabel('三维位置误差  /  cm')
        a.set_xlabel('建图路线时间  /  s')
        h=np.genfromtxt(scores/(scene+'.holdout.csv'),names=True,delimiter=',')
        a=ax[2,j]
        a.fill_between(h['timestamp_s'],100*h['coverage'],100,color='#d6dfe5',label='未命中')
        a.fill_between(h['timestamp_s'],100*h['within_5cm'],100*h['coverage'],color='#f1b067',label='误差超过 5 cm')
        a.fill_between(h['timestamp_s'],0,100*h['within_5cm'],color='#008b82',label='误差不超过 5 cm')
        a.set_ylim(0,100);a.set_xlim(0,h['timestamp_s'][-1])
        a.set_xlabel('独立路线时间  /  s')
        a.set_title('5 cm 深度达标率    %.1f%%'%(geo['holdout_within_5cm']*100),loc='left',size=11)
        if j==0:a.set_ylabel('有效真值像素占比  /  %')
    isolated=root.parent/'isolated'
    if (isolated/'scores/skokloster-castle.surface.json').is_file():
        for src,target in [(isolated/'scores/skokloster-castle.surface.json','isolated.json'),
                           (isolated/'output/skokloster-castle-1/stats.json','isolated_stats.json')]:
            shutil.copyfile(src,dest/'skokloster-castle'/target)
    fig.subplots_adjust(left=.075,right=.975,top=.865,bottom=.115,wspace=.25,hspace=.61)
    fig.text(.073,.95,'RI-4438   /   三场景建图与独立视角验证',size=19,weight='bold')
    fig.text(.073,.907,'首帧定姿，尺度固定。每列中排使用独立纵轴，底排按全部有效真值像素计分。',size=11,color='#475569')
    fig.legend(*ax[0,0].get_legend_handles_labels(),ncol=4,loc='upper right',bbox_to_anchor=(.98,.965),frameon=False)
    fig.legend(*ax[2,0].get_legend_handles_labels(),ncol=3,loc='lower center',bbox_to_anchor=(.5,.015),frameon=False)
    fig.savefig(dest/'quality.png',dpi=155)
    write_csv(dest/'metrics.csv',records)
    write_csv(dest/'pct_segments.csv',queries)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('dest',type=Path)
    a=parser.parse_args()
    main(a.root.resolve(),a.dest)
