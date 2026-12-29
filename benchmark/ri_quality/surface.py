#!/usr/bin/env python3
"""用真值深度与首帧定姿评估 RI 的重建网格，第二条路线专用于新视角验证。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

DEPTH_MIN, DEPTH_MAX = .25, 5.5
FRAME_STRIDE, PIXEL_STRIDE = 5, 4
VOXEL_M, N_SAMPLES, SEED = .02, 200_000, 4438


def load_route(directory, base_camera):
    """TUM 真值为世界系下的机身位姿，深度使用相机 RDF 光学坐标。"""
    meta = json.loads((directory/'run.json').read_text())
    intrinsics = meta['capture']['calibration']['rgb']
    w, h = intrinsics['resolution']
    k = np.array(intrinsics['k']).reshape(3, 3)
    times = np.loadtxt(directory/'frames.txt')
    gt = np.loadtxt(directory/'raw_gt.txt')
    np.testing.assert_allclose(times, gt[:, 0], rtol=0., atol=1e-8)
    if not (directory/'DONE').is_file() or (directory/'depth.bin').stat().st_size != len(gt)*w*h*4:
        raise ValueError(f'Incomplete depth stream in {directory}')
    depth = np.memmap(directory/'depth.bin', mode='r', dtype='<f4', shape=(len(gt), h, w))
    body = np.tile(np.eye(4), (len(gt), 1, 1))
    body[:, :3, :3] = Rotation.from_quat(gt[:, 4:8]).as_matrix()
    body[:, :3, 3] = gt[:, 1:4]
    # Habitat 以边界为原点，相机主点在图像中心，首个像素中心为 (0.5, 0.5)。
    start = PIXEL_STRIDE//2
    v, u = np.mgrid[start:h:PIXEL_STRIDE, start:w:PIXEL_STRIDE]
    dirs = np.stack([(u+.5-k[0, 2])/k[0, 0], (v+.5-k[1, 2])/k[1, 1],
                     np.ones_like(v)], -1).astype(np.float32)

    def samples():
        for i in range(0, len(gt), FRAME_STRIDE):
            z = depth[i, start::PIXEL_STRIDE, start::PIXEL_STRIDE]
            mask = (z > DEPTH_MIN) & (z < DEPTH_MAX)
            pose = body[i] @ base_camera
            yield i, times[i], pose[:3, 3].astype(np.float32), dirs[mask] @ pose[:3, :3].T.astype(np.float32), z[mask]

    return body[0], meta, samples()


def reference_cloud(samples):
    # 在相同体素中取质心，每处表面只计一票，减少慢行和驻留的重复加权。
    points = [origin + directions*z[:, None] for _, _, origin, directions, z in samples]
    dense = np.concatenate(points)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(dense))
    cloud = np.asarray(pcd.voxel_down_sample(VOXEL_M).points).copy()
    return cloud, len(dense)


def sample_mesh(verts, faces):
    # 按三角形面积分配权重，不计孤立顶点及零面积退化三角形。
    a, b, c = np.moveaxis(verts[faces], 1, 0)
    area = np.linalg.norm(np.cross(b-a, c-a), axis=1)*.5
    if not np.isfinite(area).all() or area.sum() <= 0.:
        raise ValueError('Invalid mesh geometry')
    rng = np.random.default_rng(SEED)
    ids = rng.choice(len(area), N_SAMPLES, p=area/area.sum())
    u, v = rng.random((2, N_SAMPLES, 1))
    s = np.sqrt(u)
    return (1.-s)*a[ids] + s*((1.-v)*b[ids] + v*c[ids]), float(area.sum())


def ray_scene(verts, faces):
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(np.ascontiguousarray(verts, dtype=np.float32),
                        np.ascontiguousarray(faces, dtype=np.uint32))
    return scene


def geometric_scores(verts, faces, scene, reference):
    pred, area = sample_mesh(verts, faces)
    # 正向为均匀采样面到参考点的最近距离，反向为参考点到重建三角面的精确最近距离。
    accuracy = cKDTree(reference).query(pred, workers=2)[0]
    completeness = scene.compute_distance(reference.astype(np.float32), nthreads=2).numpy().astype(float)
    scores = dict(vertices=len(verts), triangles=len(faces), mesh_area_m2=area, reference_points=len(reference))
    for label, errors in [('accuracy', accuracy), ('completeness', completeness)]:
        scores[label+'_mean_m'] = float(errors.mean())
        scores[label+'_median_m'] = float(np.median(errors))
        scores[label+'_p95_m'] = float(np.percentile(errors, 95))
    scores['chamfer_l1_m'] = .5*(scores['accuracy_mean_m'] + scores['completeness_mean_m'])
    for cm in (5, 10):
        p = float(np.mean(accuracy <= cm/100.))
        r = float(np.mean(completeness <= cm/100.))
        scores[f'precision_{cm}cm'] = p
        scores[f'recall_{cm}cm'] = r
        scores[f'f1_{cm}cm'] = 2*p*r/(p+r) if p+r else 0.
    return scores


def holdout_scores(scene, samples):
    # 第二条轨迹的相机真值只用于评价。光线 z 分量在光学系中为 1，t_hit 直接是米制轴向深度。
    rows, residuals = [], []
    for i, t, origin, directions, z in samples:
        if not len(z):
            continue
        rays = np.column_stack([np.broadcast_to(origin, directions.shape), directions])
        ray_depth = scene.cast_rays(rays, nthreads=2)['t_hit'].numpy()
        hit = np.isfinite(ray_depth) & (ray_depth > 0)
        err = ray_depth[hit] - z[hit]
        residuals.append(err)
        rows.append(dict(frame=i, timestamp_s=t, valid=len(z), hit=len(err), coverage=len(err)/len(z),
                         mae_m=float(np.mean(np.abs(err))) if len(err) else None,
                         within_5cm=int((np.abs(err) <= .05).sum())/len(z),
                         within_10cm=int((np.abs(err) <= .10).sum())/len(z)))
    if not rows:
        raise ValueError('No valid reference depths in the second route')
    errors = np.concatenate(residuals).astype(float)
    total = sum(row['valid'] for row in rows)
    # 未命中不进入有界深度误差，但计作 5 cm 和 10 cm 达标率的失败，不能通过删点抬高达标率。
    scores = dict(holdout_frames=len(rows), holdout_valid=total, holdout_hits=len(errors),
                  holdout_coverage=len(errors)/total,
                  holdout_mae_m=float(np.mean(np.abs(errors))) if len(errors) else None,
                  holdout_rmse_m=float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
                  holdout_p95_m=float(np.percentile(np.abs(errors), 95)) if len(errors) else None,
                  holdout_within_5cm=int((np.abs(errors) <= .05).sum())/total,
                  holdout_within_10cm=int((np.abs(errors) <= .10).sum())/total,
                  holdout_near_error_gt_10cm=int((errors < -.10).sum())/total,
                  holdout_far_error_gt_10cm=int((errors > .10).sum())/total)
    return scores, rows


def evaluate(root, name):
    camera = np.loadtxt(root/'extrinsics.txt')
    np.testing.assert_allclose(camera[:3, :3].T @ camera[:3, :3], np.eye(3), atol=1.e-6)
    first, a, observations = load_route(root/'data'/(name+'-1'), camera)
    _, b, test = load_route(root/'data'/(name+'-2'), camera)
    if a['source_sha256'] != b['source_sha256'] or a['rep'] != 1 or b['rep'] != 2:
        raise ValueError('Expected two distinct routes in the same scene')
    path = root/'output'/(name+'-1')/'backend/mesh.ply'
    if not path.is_file():
        raise FileNotFoundError(path)
    mesh = o3d.io.read_triangle_mesh(str(path))
    if not mesh.has_triangles():
        raise ValueError(f'Empty mesh {path}')
    # 经首帧真值位姿变换到共同世界系，固定尺度，不做 ICP 或全局拟合。
    mesh.transform(first)
    verts, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    scene = ray_scene(verts, faces)
    reference, n = reference_cloud(observations)
    scores = dict(scene=name, mesh_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  source_sha256=a['source_sha256'], open3d_version=o3d.__version__,
                  frame_stride=FRAME_STRIDE, pixel_stride=PIXEL_STRIDE, gt_depth_limits_m=[DEPTH_MIN, DEPTH_MAX],
                  reference_voxel_m=VOXEL_M, mesh_samples=N_SAMPLES, seed=SEED,
                  reference_raw_points=n, world_from_map=first.tolist(), base_from_camera=camera.tolist())
    scores.update(geometric_scores(verts, faces, scene, reference))
    independent, rows = holdout_scores(scene, test)
    scores.update(independent)
    out = root/'scores'
    out.mkdir(parents=True, exist_ok=True)
    with (out/(name+'.holdout.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    result = json.dumps(scores, allow_nan=False, indent=2)+'\n'
    (out/(name+'.surface.json')).write_text(result)
    print(result)


def verify_glb(root, name, glb):
    """直接在输入 GLB 上求首帧深度，独立检查坐标变换和像素中心约定。"""
    _, meta, frames = load_route(root/'data'/(name+'-1'), np.loadtxt(root/'extrinsics.txt'))
    if hashlib.sha256(glb.read_bytes()).hexdigest() != meta['source_sha256']:
        raise ValueError(f'Unexpected GLB digest for {glb}')
    mesh = o3d.io.read_triangle_mesh(str(glb))
    # 三个 Habitat 测试场景原始 GLB 均使用 Z 向上。先转到 Habitat，再转到路线 FLU 世界系。
    verts = np.asarray(mesh.vertices)[:, [1, 0, 2]] * [1., -1., 1.]
    scene = ray_scene(verts, np.asarray(mesh.triangles))
    index, _, origin, directions, z = next(frames)
    rays = np.column_stack([np.broadcast_to(origin, directions.shape), directions])
    ray_z = scene.cast_rays(rays, nthreads=2)['t_hit'].numpy()
    errors = np.abs(z-ray_z)
    check = dict(scene=name, source_sha256=meta['source_sha256'], sampled_pixels=len(z),
                 frame=index, pixel_stride=PIXEL_STRIDE, median_m=float(np.median(errors)),
                 within_5mm=float(np.mean(errors < .005)))
    output = root/'scores'
    output.mkdir(exist_ok=True, parents=True)
    # 复核第二趟达标率最低的视角，区分“无命中”和“命中错误表面”。
    table = output/(name+'.holdout.csv')
    if table.is_file():
        with table.open() as f:
            worst = min(csv.DictReader(f), key=lambda row: float(row['within_10cm']))
        first, _, _ = load_route(root/'data'/(name+'-1'), np.loadtxt(root/'extrinsics.txt'))
        _, _, samples = load_route(root/'data'/(name+'-2'), np.loadtxt(root/'extrinsics.txt'))
        i, t, o, d, z = next(s for s in samples if s[0] == int(worst['frame']))
        mapped = o3d.io.read_triangle_mesh(str(root/'output'/(name+'-1')/'backend/mesh.ply'))
        mapped.transform(first)
        recon = ray_scene(np.asarray(mapped.vertices), np.asarray(mapped.triangles))
        rays = np.column_stack([np.broadcast_to(o, d.shape), d])
        gt_depth = scene.cast_rays(rays, nthreads=2)['t_hit'].numpy()
        pred = recon.cast_rays(rays, nthreads=2)['t_hit'].numpy()
        hits = pred[np.isfinite(pred) & (pred > 0.)]
        check['worst_holdout'] = dict(frame=i, timestamp_s=float(t), valid=len(z), hits=len(hits),
                                      within_10cm=float(worst['within_10cm']),
                                      original_vs_render_median_abs_m=float(np.median(np.abs(gt_depth-z))),
                                      rendered_median_m=float(np.median(z)),
                                      predicted_hit_median_m=float(np.median(hits)) if len(hits) else None)
    result = json.dumps(check, allow_nan=False, indent=2)+'\n'
    (output/(name+'.glb_check.json')).write_text(result)
    print(result)
    if check['within_5mm'] < .99:
        raise RuntimeError(f'Check optical calibration, GLB axes and pixel convention for {name}')


def self_test():
    # 离轴射线命中 z=2 的正方形。第三根射线未命中，第四根故意使用 20 cm 的深度偏差。
    verts = np.array([[-1,-1,2], [1,-1,2], [1,1,2], [-1,1,2]], dtype=float)
    faces = np.array([[0,1,2], [0,2,3]])
    scene = ray_scene(verts, faces)
    directions = np.array([[0,0,1], [.25,.20,1], [.75,0,1], [-.25,.25,1]], dtype=np.float32)
    z = np.array([2.,2.,2.,1.8], dtype=np.float32)
    scores, _ = holdout_scores(scene, [(1,.1,np.zeros(3, dtype=np.float32),directions,z)])
    np.testing.assert_allclose([scores['holdout_coverage'], scores['holdout_within_5cm'],
                                scores['holdout_mae_m']], [.75,.5,.2/3], atol=1.e-6)
    xy = np.mgrid[-1.:1.:101j, -1.:1.:101j].reshape(2, -1).T
    ref = np.column_stack([xy, np.full(len(xy), 2.)])
    correct = geometric_scores(verts, faces, scene, ref)
    displaced = geometric_scores(verts, faces, scene, ref+[0,0,.08])
    np.testing.assert_allclose([correct['mesh_area_m2'], correct['f1_5cm'], displaced['f1_5cm'],
                                displaced['f1_10cm'], displaced['completeness_mean_m']],
                               [4.,1.,0.,1.,.08], atol=1.e-6)
    print('Surface and ray-depth self-tests passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--scene')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--check-glb', type=Path, help='只核对原场景 GLB 首帧射线深度')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.root and args.scene and args.check_glb:
        verify_glb(args.root, args.scene, args.check_glb)
    elif args.root and args.scene:
        evaluate(args.root, args.scene)
    else:
        parser.error('Supply --root and --scene, or --self-test')
