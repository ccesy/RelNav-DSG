"""用 Habitat 原始场景和已有公开走廊路线生成 RI 双目及 RGB-D。"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import cv2
import habitat_sim as h
import numpy as np
import quaternion

HERE = Path(__file__).resolve().parent
SCENES = ('apartment_1','van-gogh-room','skokloster-castle')
W, H = 848, 480
PITCH = math.radians(10)
F = .5*W/math.tan(math.radians(43.5))
C,S = math.cos(PITCH), math.sin(PITCH)
RIG = np.array([[0,-S,C,.170+.016*C],[-1,0,0,0],[0,-C,-S,.040-.016*S],[0,0,0,1.]])


def render(root, scene_file, corrections):
    scene = scene_file.stem
    cfg = h.SimulatorConfiguration()
    cfg.scene_id = str(scene_file)
    cfg.enable_physics = False
    cfg.gpu_device_id = 0
    agent = h.agent.AgentConfiguration()
    specs = []
    for name,x in [('left',-.025), ('right',.025), ('rgb',0.), ('depth',0.)]:
        spec=h.CameraSensorSpec()
        # Habitat 前方为 -Z、上方为 +Y，图像光轴相对水平向下倾斜。
        spec.uuid=name
        spec.position=[x,float(RIG[2,3]),float(-RIG[0,3])]
        spec.orientation=[-PITCH,0.,0.]
        spec.hfov=87.
        spec.resolution=[H,W]
        spec.near=.1
        spec.far=30.
        spec.sensor_type=h.SensorType.DEPTH if name=='depth' else h.SensorType.COLOR
        specs.append(spec)
    agent.sensor_specifications=specs
    sim=h.Simulator(h.Configuration(cfg,[agent]))
    try:
        for rep in [1,2]:
            seq=f'{scene}-{rep}'
            out=root/'data'/seq
            out.mkdir(parents=True,exist_ok=False)
            gt=np.loadtxt(HERE/'routes'/seq/'raw_gt.txt')
            # 同一场景两条路线使用同一个固定地面基准，避免把 navmesh 代理高度当作地板。
            drop=corrections[scene]
            gt[:,3]-=.11+drop
            files={name:(out/(name+'.bin')).open('wb') for name in (['rgb','depth','left','right'] if rep==1 else ['depth'])}
            valid,nav=[],[]
            for i,(t,u,v,z,_,_,qz,qw) in enumerate(gt):
                pose=h.AgentState()
                pose.position=[-v,z,-u]
                pose.rotation=np.quaternion(qw,0.,qz,0.)
                sim.get_agent(0).set_state(pose)
                if i==0:
                    optical=sim.get_agent(0).get_state().sensor_states['depth']
                    axis=quaternion.rotate_vectors(optical.rotation,[0,0,-1])
                    local=quaternion.rotate_vectors(pose.rotation.inverse(),axis)
                    np.testing.assert_allclose(local,[0,-S,-C],atol=2e-6)
                nav.append(sim.pathfinder.is_navigable(np.array([-v,z-.25,-u],np.float32),.10))
                obs=sim.get_sensor_observations()
                if rep==1:
                    for side in ('left','right'):
                        cv2.cvtColor(obs[side],cv2.COLOR_RGBA2GRAY).tofile(files[side])
                    obs['rgb'][:,:,:3].tofile(files['rgb'])
                depth=obs['depth']
                depth[(depth<.20)|(depth>10.)]=np.nan
                depth.tofile(files['depth'])
                valid.append(np.mean((depth>.25)&(depth<5.5)))
            for f in files.values():
                f.close()
            np.savetxt(out/'raw_gt.txt',gt,fmt='%.12f')
            np.savetxt(out/'frames.txt',gt[:,0],fmt='%.9f')
            meta=dict(scene=scene,source_sha256=hashlib.sha256(scene_file.read_bytes()).hexdigest(),
                      count=len(gt),rep=rep,fps=30,height_m=.25,navmesh_drop_m=drop,pitch_deg=10,navmesh_fraction=float(np.mean(nav)),
                      valid_fraction=float(np.mean(valid)),length_m=float(np.linalg.norm(np.diff(gt[:,1:4],axis=0),axis=1).sum()),
                      capture={'calibration':{'rgb':{'k':[F,0.,424.,0.,F,240.,0.,0.,1.],'resolution':[W,H]}}})
            (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n')
            (out/'DONE').touch()
            print(seq,meta,flush=True)
    finally:
        sim.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--scenes',type=Path,default=Path.home()/'habitat-data/scene_datasets/habitat-test-scenes')
    p.add_argument('--offsets',type=Path,help='相对导航面的基准高度修正，单位 m')
    args=p.parse_args()
    corrections=json.loads(args.offsets.read_text()) if args.offsets else dict.fromkeys(SCENES,0.)
    args.root.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    np.savetxt(args.root/'extrinsics.txt',RIG)
    for name in SCENES:
        render(args.root,args.scenes/(name+'.glb'),corrections)
