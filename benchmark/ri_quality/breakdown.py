"""对照光轴深度及欧氏距离两种可见区域，分解近处伪面和远场缺失。"""
from pathlib import Path
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
import sys,json
import surface as s

def run(root,scene):
    start,meta,frames=s.load_route(root/'data'/(scene+'-1'),np.loadtxt(root/'extrinsics.txt'))
    mesh=o3d.io.read_triangle_mesh(str(root/'output'/(scene+'-1')/'backend/mesh.ply'))
    mesh.transform(start)
    verts,faces=np.asarray(mesh.vertices),np.asarray(mesh.triangles)
    ray=s.ray_scene(verts,faces)
    points=[]
    for _,_,origin,dirs,z in frames:
        dist=z*np.linalg.norm(dirs,axis=1)
        points.append(origin+dirs[dist<5.5]*z[dist<5.5,None])
    radial=np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.concatenate(points))).voxel_down_sample(.02).points).copy()
    del points
    cloud,_=s.reference_cloud(s.load_route(root/'data'/(scene+'-1'),np.loadtxt(root/'extrinsics.txt'))[2])
    d=ray.compute_distance(cloud.astype(np.float32),nthreads=2).numpy()
    z=cloud[:,2]-start[2,3]+.25
    def stats(sel):
        if not sel.any(): return dict(n=0,missing_10cm=0)
        return dict(n=int(sel.sum()),recall_5cm=float((d[sel]<=.05).mean()),missing_10cm=int((d[sel]>.10).sum()),p95_m=float(np.percentile(d[sel],95)))
    # 分层统计各自的真值点，避免用三角形面积分布掩盖漏建。
    bands={str(low):stats((z>=low)&(z<high)) for low,high in [(-10,.1),(.1,.6),(.6,1.2),(1.2,10)] if np.any((z>=low)&(z<high))}
    result=dict(bands=bands,radial=s.geometric_scores(verts,faces,ray,radial),outside_radial_3cm=stats(cKDTree(radial).query(cloud,workers=2)[0]>.03))
    total=np.zeros((4,5),np.int64)
    for _,_,origin,dirs,gt in s.load_route(root/'data'/(scene+'-2'),np.loadtxt(root/'extrinsics.txt'))[2]:
        hit=ray.cast_rays(np.column_stack((np.broadcast_to(origin,dirs.shape),dirs)),nthreads=2)['t_hit'].numpy()
        for i,mask in enumerate([gt<1,(gt>=1)&(gt<3),gt>=3,gt*np.linalg.norm(dirs,axis=1)<5.5]):
            total[i]+=np.array([mask.sum(),(mask&np.isfinite(hit)).sum(),(mask&(hit<.20)).sum(),
                               (mask&(np.abs(hit-gt)<=.05)).sum(),(mask&(np.abs(hit-gt)<=.10)).sum()])
    result['holdout']={k:dict(zip(['valid','hit','too_near_20cm','within_5cm','within_10cm'],map(int,row))) for k,row in zip(['0.25-1','1-3','3-5.5','radial'],total)}
    (root/'scores'/(scene+'.breakdown.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    for name in ('apartment_1','van-gogh-room','skokloster-castle'):
        run(Path(sys.argv[1]),name)
