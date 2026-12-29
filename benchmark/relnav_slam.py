"""Replay recorded or recomputed odometry and RGB-D into ReLNav in an isolated ROS domain."""
import argparse
from array import array
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from pose_graph_tools_msgs.msg import PoseGraph, PoseGraphEdge
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from scipy.spatial.transform import Rotation, Slerp
from sensor_msgs.msg import CameraInfo, Image
from tf2_msgs.msg import TFMessage
from std_msgs.msg import Bool
from relnav_msgs.msg import KeyframeInfo
from std_srvs.srv import Trigger
from hydra_msgs.msg import DsgUpdate
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from score import SLAM, _poses, _sample


def transform(stamp, parent, child, pose):
    msg = TransformStamped()
    msg.header.frame_id, msg.child_frame_id = parent, child
    msg.header.stamp = stamp
    p, q = msg.transform.translation, msg.transform.rotation
    p.x, p.y, p.z, q.x, q.y, q.z, q.w = map(float, pose)
    return msg


def odometry_msg(stamp, parent, child, pose, covariance):
    msg = Odometry()
    msg.header.frame_id, msg.child_frame_id = parent, child
    msg.header.stamp = stamp
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    p.x, p.y, p.z, q.x, q.y, q.z, q.w = map(float, pose)
    msg.pose.covariance[:] = covariance
    return msg


def load_vio_covariances(source, odom_stamps):
    cov_path = source / 'raw_vio_cov.bin'
    if not cov_path.is_file() or not cov_path.stat().st_size:
        return None
    raw = np.fromfile(cov_path, dtype=np.float64)
    if len(raw) % 22 == 0 and (len(raw) // 22 == len(odom_stamps) or len(raw) % 37 != 0):
        table = raw.reshape(-1, 22)
        stamps_ns = np.rint(table[:, 0] * 1e9).astype(np.int64)
        mats = np.zeros((len(table), 6, 6), dtype=np.float64)
        r, c = np.triu_indices(6)
        mats[:, r, c] = table[:, 1:]
        mats[:, c, r] = table[:, 1:]
        flat = mats.reshape(-1, 36)
    elif len(raw) % 37 == 0:
        table = raw.reshape(-1, 37)
        stamps_ns = np.rint(table[:, 0] * 1e9).astype(np.int64)
        flat = table[:, 1:]
    else:
        raise ValueError(f'Unexpected raw_vio_cov.bin float64 count {len(raw)} in {cov_path}')
    target_ns = np.rint(odom_stamps * 1e9).astype(np.int64)
    idx = np.searchsorted(stamps_ns, target_ns)
    if np.any(idx >= len(stamps_ns)) or not np.array_equal(stamps_ns[idx], target_ns):
        raise ValueError(f'Timestamp mismatch between raw_vio.txt and {cov_path}')
    return flat[idx].tolist()


def camera_trajectory(poses, raw_nodes, optimized, base_camera):
    """Offline SE(3) interpolation of the correction, restricted to the localized interval."""
    def matrices(rows):
        result = np.tile(np.eye(4), (len(rows), 1, 1))
        result[:, :3, :3] = Rotation.from_quat(rows[:, 3:]).as_matrix()
        result[:, :3, 3] = rows[:, :3]
        return result

    times = optimized[:, 0]
    raw = np.array([[p.position.x, p.position.y, p.position.z, p.orientation.x,
                     p.orientation.y, p.orientation.z, p.orientation.w] for p in raw_nodes[:len(times)]])
    correction = matrices(optimized[:, 1:]) @ np.linalg.inv(matrices(raw))
    grid = poses[(poses[:, 0] >= times[0]) & (poses[:, 0] <= times[-1])]
    if not len(grid):
        return np.empty((0, 8))
    # Match GlobalTsdfDsgRebuilder::integrate for the mapping_before frames.
    interpolated = np.repeat(correction[:1], len(grid), axis=0)
    if len(times) > 1:
        for axis in range(3):
            interpolated[:, axis, 3] = np.interp(grid[:, 0], times, correction[:, axis, 3])
        rotation = Slerp(times, Rotation.from_matrix(correction[:, :3, :3]))
        interpolated[:, :3, :3] = rotation(grid[:, 0]).as_matrix()
    camera = interpolated @ matrices(grid[:, 1:]) @ matrices(np.array([base_camera]))[0]
    return np.column_stack((grid[:, 0], camera[:, :3, 3], Rotation.from_matrix(camera[:, :3, :3]).as_quat()))


def replay(source, output, process, vio_file):
    frames = np.loadtxt(source / 'frames.txt')
    if not vio_file.is_file() or not vio_file.stat().st_size:
        raise ValueError('轨迹需至少两条有效的八列位姿数据')
    odom = _poses(np.loadtxt(vio_file, ndmin=2))
    stereo = vio_file.suffix == '.tum'
    odom_covs = ([[0.] * 36] * len(odom) if stereo else load_vio_covariances(vio_file.parent, odom[:, 0]))
    _, poses = _sample(odom, frames)
    calib = json.loads((source / 'run.json').read_text())['capture']['calibration']['rgb']
    # These two recorded Go2 profiles have different image sizes and the same binary layout.
    pixels, remainder = divmod((source / 'depth.bin').stat().st_size, len(frames) * 4)
    assert not remainder
    width, height = {424*240: (424, 240), 640*480: (640, 480)}[pixels]
    info = CameraInfo(height=height, width=width, distortion_model='plumb_bob',
                      k=calib['k'], p=calib['p'], d=calib['d'])
    info.header.frame_id = calib['frame']
    info.r = np.eye(3).flatten().tolist()
    node = rclpy.create_node('relnav_benchmark')
    camera = '/go2/camera/'
    camera_info = node.create_publisher(CameraInfo, camera + 'color/camera_info', 5)
    clock = node.create_publisher(Clock, '/clock', 10)
    odom_pub = node.create_publisher(Odometry, '/ov_msckf/odom_base', 256)
    dynamic = TransformBroadcaster(node)
    static = StaticTransformBroadcaster(node)
    # Compose the two fixed offsets and optical rotation in go2/urdf/d435i.xacro.
    base_camera = [.343, 0., .055, -.5, .5, -.5, .5]
    static.sendTransform(transform(Time().to_msg(), 'base_link', calib['frame'], base_camera))
    streams = []
    for name, topic, fmt, step in [('rgb', 'color/image_raw', 'rgb8', info.width*3),
                                   ('depth', 'depth/image_rect_raw', '32FC1', info.width*4)]:
        pub = node.create_publisher(Image, camera + topic, 5)
        data = np.memmap(source / (name + '.bin'), dtype=np.uint8, mode='r',
                         shape=(len(frames), info.height*step))
        streams.append((pub, data, Image(width=info.width, height=info.height, encoding=fmt, step=step)))

    corrections, graphs, loops, labels = [], [], [], []
    degraded, updates = [], []
    raw_nodes, tf_arrivals, keyframe_info = [], [], []
    last_graph = None

    def record_tf(msg):
        for tf in msg.transforms:
            if (tf.header.frame_id, tf.child_frame_id) == ('map', 'odom'):
                stamp = tf.header.stamp
                p, q = tf.transform.translation, tf.transform.rotation
                tf_arrivals.append(time.monotonic())
                corrections.append([stamp.sec + stamp.nanosec / 1e9, p.x, p.y, p.z, q.x, q.y, q.z, q.w])

    def record_graph(msg):
        nonlocal last_graph
        last_graph = msg
        graphs.append([len(msg.nodes), len(msg.edges),
                       sum(e.type == PoseGraphEdge.LOOPCLOSE for e in msg.edges),
                       sum(e.type == PoseGraphEdge.REJECTED_LOOPCLOSE for e in msg.edges)])

    def record_loops(msg):
        if msg.nodes[-1].key != len(raw_nodes):
            raise RuntimeError("Missing raw PGO increment")
        raw_nodes.append(msg.nodes[-1].pose)
        loops.extend([e.key_from, e.key_to] for e in msg.edges if e.type == PoseGraphEdge.LOOPCLOSE)

    node.create_subscription(KeyframeInfo, '/relnav/pgo/keyframe_info', lambda m: keyframe_info.append(
        (Time.from_msg(m.header.stamp).nanoseconds, m.velocity_jump)), 100)
    node.create_subscription(TFMessage, '/tf', record_tf, 100)
    node.create_subscription(PoseGraph, '/hydra/backend/pose_graph', record_graph, 10)
    node.create_subscription(PoseGraph, '/relnav/pgo/pose_graph_raw', record_loops, 100)
    node.create_subscription(Image, '/semantic/label_image', lambda m: labels.append(m.header.stamp), 5)

    node.create_subscription(Bool, '/relnav/localization_degraded', lambda m: degraded.append(m.data), 10)
    node.create_subscription(DsgUpdate, '/hydra/backend/dsg', lambda m: updates.append(m.full_update), 1)
    rebuild = node.create_client(Trigger, '/relnav/rebuild_global_map')

    def spin_until(deadline):
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=max(0., deadline - time.monotonic()))

    # Hydra reads extrinsics and a camera calibration before subscribing to images.
    start = time.monotonic()
    while not (node.count_publishers('/relnav/pgo/pose_graph_raw') and rebuild.service_is_ready()
               and (odom_covs is None or odom_pub.get_subscription_count() >= 1)
               and node.count_subscribers('/relnav/pgo/pose_graph_raw') >= 2
               and node.count_subscribers('/semantic/label_image') >= 2
               and node.count_subscribers('/relnav/online/label_image')
               and all(pub.get_subscription_count() for pub, _, _ in streams)):
        if process.poll() is not None or time.monotonic() - start > 60:
            raise RuntimeError('SLAM pipeline did not start. See ' + str(output.with_suffix('.log')))
        camera_info.publish(info)
        spin_until(time.monotonic() + .1)

    print(source.name, 'ready', 'with_cov=' + str(odom_covs is not None), flush=True)
    start = time.monotonic()
    # Preserve OpenVINS' native Odometry + TF stream, including gaps. RGB-D is slower than odometry.
    j = 0
    for i, t in enumerate(frames):
        while j < len(odom) and odom[j, 0] <= t:
            ts = odom[j, 0]
            spin_until(start + ts - frames[0])
            stamp = Time(nanoseconds=round(ts*1e9)).to_msg()
            clock.publish(Clock(clock=stamp))
            if odom_covs is not None:
                odom_pub.publish(odometry_msg(stamp, 'odom', 'base_link', odom[j, 1:], odom_covs[j]))
            dynamic.sendTransform(transform(stamp, 'odom', 'base_link', odom[j, 1:]))
            j += 1
        spin_until(start + t - frames[0])
        stamp = Time(nanoseconds=round(t*1e9)).to_msg()
        if not j or odom[j-1, 0] != t:
            clock.publish(Clock(clock=stamp))
        info.header.stamp = stamp
        camera_info.publish(info)
        for pub, data, img in streams:
            img.header = info.header
            img.data = array('B', data[i].tobytes())
            pub.publish(img)
    spin_until(time.monotonic() + 2.)
    if not last_graph or not updates or not all(updates) or not degraded:
        raise RuntimeError('Missing graph, full DSG or localization status for ' + source.name)
    if not any(degraded):
        rebuilt = False
        for _ in range(4):
            if process.poll() is not None:
                break
            future = rebuild.call_async(Trigger.Request())
            rclpy.spin_until_future_complete(node, future, timeout_sec=15)
            if future.done() and future.result() is not None and future.result().success:
                rebuilt = True
                break
            rebuild.remove_pending_request(future)
        if not rebuilt:
            raise RuntimeError('Global rebuild failed for ' + source.name)
    node.destroy_node()
    if not labels or len(corrections) < 2:
        raise RuntimeError('Missing ReLNav output for ' + source.name)

    tf = np.asarray(corrections)
    tf_dt = np.diff(tf[:, 0])
    assert np.all(tf_dt >= 0)
    vio_dt = np.diff(odom[:, 0])
    vio_missing = (int(np.count_nonzero(~np.isin(frames, odom[:, 0]))) if stereo else
                   max(0, int(round((odom[-1, 0] - odom[0, 0]) / 0.002)) + 1 - len(odom)))
    np.savetxt(output.with_suffix('.tf.txt'), corrections, fmt='%.12f')
    stats = dict(images=len(frames), labels=len(labels), verified_pairs=loops,
                 graph_updates=len(graphs), map_tf=len(corrections),
                 vio_missing_samples=vio_missing,
                 max_vio_gap_s=float(vio_dt.max()),
                 max_tf_stamp_gap_s=float(tf_dt.max()),
                 repeat_tf_stamps=int(np.sum(tf_dt == 0)))
    stats.update(odometry=str(vio_file), odom_covariance_replayed=odom_covs is not None and not stereo,
                 velocity_jump_ns=[t for t, jump in keyframe_info if jump],
                 info_count=len(keyframe_info))
    stats.update(degraded=any(degraded), full_updates=len(updates), width=width, height=height)
    geometry = np.array([[n.header.stamp.sec + n.header.stamp.nanosec/1e9,
                          n.pose.position.x, n.pose.position.y, n.pose.position.z,
                          n.pose.orientation.x, n.pose.orientation.y, n.pose.orientation.z, n.pose.orientation.w]
                         for n in last_graph.nodes])
    np.savetxt(output.with_suffix('.keyframes.tum'), geometry, fmt='%.12f')
    cameras = camera_trajectory(poses, raw_nodes, geometry, base_camera)
    np.savetxt(output.with_suffix('.camera.tum'), cameras, fmt='%.12f')
    stats['tail_after_last_keyframe'] = int(np.count_nonzero(frames > geometry[-1, 0]))
    stats['max_tf_arrival_s'] = float(np.diff(tf_arrivals).max())
    stats['keyframe_span_m'] = float(np.linalg.norm(geometry[0, 1:4] - geometry[-1, 1:4]))
    residuals = []
    for edge in last_graph.edges:
        if edge.type == PoseGraphEdge.LOOPCLOSE:
            a, b = geometry[edge.key_from], geometry[edge.key_to]
            delta = Rotation.from_quat(a[4:]).inv().apply(b[1:4] - a[1:4])
            p = edge.pose.position
            residuals.append(float(np.linalg.norm(delta - [p.x, p.y, p.z])))
    stats['loop_residuals_m'] = residuals
    stats['loop_edges'] = [
        dict(start=e.key_from, end=e.key_to, accepted=e.type == PoseGraphEdge.LOOPCLOSE,
             translation_m=[e.pose.position.x, e.pose.position.y, e.pose.position.z])
        for e in last_graph.edges if e.type in (PoseGraphEdge.LOOPCLOSE, PoseGraphEdge.REJECTED_LOOPCLOSE)]
    stats['full_rebuild_confirmed'] = not any(degraded) and rebuilt
    if graphs:
        stats.update(zip(('nodes', 'edges', 'loops', 'rejected'), graphs[-1]))
    print(source.name, stats, flush=True)
    output.with_suffix('.json').write_text(json.dumps(stats, indent=2) + '\n')
    # Use the last map_T_odom published at or before each camera time.
    # Do not backfill startup or re-optimize earlier poses with future loop closures.
    indices = np.searchsorted(tf[:, 0], poses[:, 0], side='right') - 1
    selected = tf[indices[indices >= 0]]
    result = poses[indices >= 0]
    rotation = Rotation.from_quat(selected[:, 4:])
    result[:, 1:4] = rotation.apply(result[:, 1:4]) + selected[:, 1:4]
    result[:, 4:] = (rotation * Rotation.from_quat(result[:, 4:])).as_quat()
    np.savetxt(output.with_suffix('.tum'), result, fmt='%.12f')


def run(source, output_dir, vio_file):
    if not (source / 'DONE').is_file():
        raise ValueError('Incomplete recording: ' + str(source))
    output = output_dir / 'relnav' / source.name
    output.parent.mkdir(exist_ok=True, parents=True)
    log = output_dir / 'logs' / source.name
    log.mkdir(exist_ok=True, parents=True)
    # Only the selected frontend owns odom -> base_link.
    # The default five-second launch shutdown interrupted PGMO while saving the long route.
    cmd = ['ros2', 'launch', '--noninteractive', 'relnav_bringup', 'relnav_go2.launch.py',
           'start_simulation:=false', 'enable_vio:=false', 'enable_control:=false',
           'use_taskset:=false', 'sigterm_timeout:=60', 'hydra_log_path:=' + str(log)]
    log_file = output.with_suffix('.log')
    started_ns = time.time_ns()
    with log_file.open('w') as f:
        process = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            replay(source, output, process, vio_file)
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
            code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, cmd)
    if any('process has died' in line or 'escalating to' in line
           for line in log_file.read_text().splitlines()):
        raise RuntimeError('A SLAM process failed during replay. See ' + str(log_file))
    for name in ('mesh.ply', 'dsg.json'):
        path = log / 'backend' / name
        if not path.is_file() or path.stat().st_mtime_ns < started_ns or not path.stat().st_size:
            raise RuntimeError('Missing fresh Hydra output: ' + str(path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=SLAM)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--openvins-dir', type=Path, help='replay_openvins output parent')
    inputs.add_argument('--stereo-dir', type=Path, help='cuVSLAM stereo TUM directory')
    parser.add_argument('recordings', nargs='+', type=Path)
    args = parser.parse_args()
    if os.getenv('ROS_LOCALHOST_ONLY') != '1' or int(os.getenv('ROS_DOMAIN_ID', '0')) < 120:
        parser.error('Set ROS_LOCALHOST_ONLY=1 and use an isolated simulation domain')
    for source in args.recordings:
        rclpy.init(args=[])
        try:
            if args.stereo_dir:
                vio_file = args.stereo_dir / (source.name + '.tum')
            elif args.openvins_dir:
                vio_file = args.openvins_dir / source.name / 'raw_vio.txt'
            else:
                vio_file = source / 'raw_vio.txt'
            run(source, args.output_dir.resolve(), vio_file)
        finally:
            rclpy.try_shutdown()
