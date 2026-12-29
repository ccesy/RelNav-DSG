"""用原始 GLB 核对采样路线实际离地高度与足迹净空，区分 navmesh 与 RI 几何。"""
from pathlib import Path
import sys,json
import numpy as np
import open3d as o3d
from surface import ray_scene
root=Path(sys.argv[1])
for name in ['apartment_1','van-gogh-room','skokloster-castle']:
    model=o3d.io.read_triangle_mesh(str(Path.home()/'habitat-data/scene_datasets/habitat-test-scenes'/(name+'.glb')))
    geom=ray_scene(np.asarray(model.vertices)[:,[1,0,2]]*[1.,-1.,1.],np.asarray(model.triangles))
    results={}
    for i in [1,2]:
        body=np.loadtxt(root/'data'/f'{name}-{i}'/'raw_gt.txt')[:,1:4].astype(np.float32)
        rays=np.column_stack([body,np.tile([0.,0.,-1.],(len(body),1))]).astype(np.float32)
        z=geom.cast_rays(rays,nthreads=2)['t_hit'].numpy()
        # 每个基座取 360 条水平射线，检查该高度的周边几何；不代表完整足端碰撞。
        angle=np.arange(360)*np.pi/180.
        directions=np.column_stack((np.sin(angle),np.cos(angle),np.zeros_like(angle)))
        xy=np.concatenate([np.broadcast_to(body[:,None,:],(len(body),360,3)),
                           np.broadcast_to(directions,(len(body),360,3))],axis=2).astype(np.float32)
        gap=geom.cast_rays(xy,nthreads=2)['t_hit'].numpy().min(axis=1)
        results[str(i)]=dict(floor_height_p05_median_p95_m=np.percentile(z[np.isfinite(z)],[5,50,95]).tolist(),
                             no_ground=int((~np.isfinite(z)).sum()),min_horizontal_m=float(np.min(gap)),
                             under_radius_frames=int((gap<.36).sum()),frames=len(body))
    print(name,results)
    (root/'scores'/(name+'.clearance.json')).write_text(json.dumps(results,indent=2)+'\n')
