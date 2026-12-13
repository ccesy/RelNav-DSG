#!/usr/bin/python3
"""Read-only Go2 VIO evaluation. TUM columns: t x y z qx qy qz qw."""
import argparse
from datetime import datetime
import json
import signal
from pathlib import Path
from time import monotonic

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from vio_metrics import evaluate


def record(seconds):
    # End sampling before shutting down the executor on Ctrl+C.
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('relnav_eval_vio')
    tracks = {'/simulation/odom': [], '/ov_msckf/odom_base': []}
    last_data = monotonic()
    next_report = 5

    def receive(msg, topic):
        nonlocal last_data
        if msg.child_frame_id != 'base_link':
            raise ValueError(f'{topic} 的机身坐标系不是 base_link')
        pose = msg.pose.pose
        p, q = pose.position, pose.orientation
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        rows = tracks[topic]
        if rows and t < rows[-1][0]:
            raise ValueError('检测到时间回退，请在同一次仿真中采样')
        if not rows or t > rows[-1][0]:
            rows.append((t, p.x, p.y, p.z, q.x, q.y, q.z, q.w))
            last_data = monotonic()

    for topic in tracks:
        node.create_subscription(Odometry, topic, lambda m, k=topic: receive(m, k),
                                 qos_profile_sensor_data)
    print(f'采集 {seconds:g} 秒仿真时间，按 Ctrl+C 可提前生成报告。', flush=True)
    previous_handler = signal.signal(signal.SIGINT, stop)
    start = progress = monotonic()
    gt, vio = tracks.values()
    previous = -1
    try:
        while not stopping and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.3)
            if gt and vio:
                duration = min(gt[-1][0], vio[-1][0]) - max(gt[0][0], vio[0][0])
                if duration > previous:
                    previous, progress = duration, monotonic()
                if duration >= seconds:
                    break
                if duration >= next_report:
                    print(f'已采集 {duration:.1f} 秒，真值 {len(gt)} 帧，VIO {len(vio)} 帧', flush=True)
                    next_report += 5
            elif monotonic() - start > 30:
                raise ValueError('未收到 ' + ', '.join(k for k in tracks if not tracks[k]))
            if monotonic() - max(progress, start) > 30 or monotonic() - last_data > 30:
                print('数据中断，评估已采集片段。')
                break
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        node.destroy_node()
        rclpy.try_shutdown()
    if min(len(gt), len(vio)) < 2:
        raise ValueError('样本不足，请确认仿真正在播放且 OpenVINS 已初始化')
    return np.asarray(gt), np.asarray(vio)


def report(gt, vio, out):
    stats, truth, estimate = evaluate(gt, vio)
    out.mkdir(parents=True, exist_ok=False)
    for name, data in [('truth', truth), ('vio_aligned', estimate), ('vio_raw', vio)]:
        np.savetxt(out / (name + '.tum'), data, fmt='%.9f')
    (out / 'metrics.json').write_text(json.dumps(stats, indent=2, allow_nan=False) + '\n')
    print(f"同步 {stats['samples']} 帧，时长 {stats['duration_s']:.2f} s，真值路程 {stats['distance_m']:.2f} m")
    print(f"位置 ATE RMSE {stats['ate_rmse_m']:.4f} m，终点误差 {stats['endpoint_error_m']:.4f} m，航向 RMSE {stats['yaw_rmse_deg']:.2f}°")
    if stats['rpe_pairs']:
        print(f"1 秒 RPE RMSE  平移 {stats['rpe_1s_rmse_m']:.4f} m，旋转 {stats['rpe_1s_rmse_deg']:.2f}°")
    print(f'结果目录  {out.resolve()}')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (xy, err) = plt.subplots(1, 2, figsize=(10, 4.6), constrained_layout=True)
    xy.plot(truth[:,1], truth[:,2], color='#182e47', lw=3.5, label='Gazebo truth')
    xy.plot(estimate[:,1], estimate[:,2], color='#e26727', lw=1.8, label='OpenVINS')
    xy.scatter(*truth[0,1:3], color='#108068', s=60, zorder=4, label='Start')
    xy.set(xlabel='X (m)', ylabel='Y (m)', title='Top view / initial alignment')
    xy.axis('equal')
    xy.legend()
    t = truth[:,0] - truth[0,0]
    error = np.linalg.norm(truth[:,1:4] - estimate[:,1:4], axis=1)
    err.plot(t, error * 100, color='#096ca0')
    err.axhline(stats['ate_rmse_m'] * 100, color='#e26727', ls='--', label='RMSE')
    err.set(xlabel='Simulation time (s)', ylabel='3D error (cm)', title='Position error', ylim=(0, None))
    err.legend()
    for ax in (xy, err):
        ax.grid(alpha=0.2)
    fig.savefig(out / 'trajectory.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=60, help='仿真秒数，默认 60')
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error('--seconds 必须大于 0')
    try:
        raw = record(args.seconds)
        report(*raw, Path('.runtime/vio-eval') / datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    except ValueError as exc:
        raise SystemExit(str(exc))
