#!/usr/bin/env python3
"""Check a running indoor simulation's ROS data, frames and optional motion.

Run after `./environments/run.sh`, in a shell sourced with ROS 2 Humble.
The default check is read-only. --drive commands a short, slow forward motion
and publishes a stop even if a check raises an exception.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import sys
import time

import yaml


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timeout', type=float, default=60.0,
                        help='Wall seconds allowed for sensors/TF to become ready')
    parser.add_argument('--drive', action='store_true',
                        help='Command forward motion and confirm odometry, then stop')
    parser.add_argument('--output', type=Path, help='Optional JSON evidence report')
    parser.add_argument('--bridge', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'car/config/bridge.yaml')
    return parser.parse_args()


def cloud_stats(msg):
    """Read real XYZ data using PointCloud2 field offsets and row stride."""
    fields = {field.name: field for field in msg.fields}
    assert all(name in fields for name in ('x', 'y', 'z')), 'XYZ fields missing'
    assert msg.width * msg.height >= 100, 'too few lidar points'
    assert len(msg.data) >= msg.row_step * msg.height, 'truncated cloud buffer'
    assert msg.point_step > 0 and msg.row_step >= msg.width * msg.point_step
    fmt = '>' if msg.is_bigendian else '<'
    formats = {7: 'f', 8: 'd'}
    xyz_fields = [fields[name] for name in ('x', 'y', 'z')]
    assert all(f.datatype in formats for f in xyz_fields), 'XYZ must be float/double'
    points = []
    # A full scan is checked once. Do not assume organized clouds: bridge versions
    # may flatten a multi-layer scan to height=1.
    for row in range(msg.height):
        for col in range(msg.width):
            base = row * msg.row_step + col * msg.point_step
            xyz = tuple(struct.unpack_from(fmt + formats[f.datatype], msg.data,
                                           base + f.offset)[0] for f in xyz_fields)
            if all(math.isfinite(v) for v in xyz):
                points.append(xyz)
    assert len(points) >= 100, 'fewer than 100 finite lidar returns'
    spans = [max(p[i] for p in points) - min(p[i] for p in points) for i in range(3)]
    assert min(spans) > 0.05, f'cloud is not spatially 3D: XYZ spans {spans}'
    return {'width': msg.width, 'height': msg.height, 'finite_points': len(points),
            'xyz_span_m': spans}


def image_stats(msg):
    assert msg.width > 0 and msg.height > 0, 'empty image dimensions'
    assert msg.step > 0 and len(msg.data) >= msg.step * msg.height, 'truncated image'
    result = {'width': msg.width, 'height': msg.height, 'encoding': msg.encoding}
    if msg.encoding in ('32FC1', '16UC1'):
        fmt = ('>' if msg.is_bigendian else '<') + ('f' if msg.encoding == '32FC1' else 'H')
        size = struct.calcsize(fmt)
        samples = []
        for y in range(0, msg.height, max(1, msg.height // 32)):
            for x in range(0, msg.width, max(1, msg.width // 32)):
                val = struct.unpack_from(fmt, msg.data, y * msg.step + x * size)[0]
                if math.isfinite(val) and val > 0:
                    samples.append(val)
        assert samples, 'depth image has no finite positive measurements'
        scale = 0.001 if msg.encoding == '16UC1' else 1.0
        result['depth_range_m'] = [min(samples) * scale, max(samples) * scale]
    else:
        assert len(set(msg.data[::max(1, len(msg.data) // 4096)])) > 1, 'image is constant'
    return result


def main():
    args = arguments()
    if args.timeout <= 0:
        raise SystemExit('--timeout must be positive')
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import CameraInfo, Image, Imu, JointState, PointCloud2
    from tf2_ros import Buffer, TransformListener

    types = {'sensor_msgs/msg/PointCloud2': PointCloud2,
             'sensor_msgs/msg/Image': Image, 'sensor_msgs/msg/CameraInfo': CameraInfo,
             'sensor_msgs/msg/Imu': Imu, 'nav_msgs/msg/Odometry': Odometry,
             'rosgraph_msgs/msg/Clock': Clock, 'sensor_msgs/msg/JointState': JointState}
    bridges = yaml.safe_load(args.bridge.read_text())
    if isinstance(bridges, dict):
        bridges = bridges.get('bridges', [])
    expected = {entry['ros_topic_name']: types[entry['ros_type_name']]
                for entry in bridges if entry.get('ros_type_name') in types
                and entry.get('direction') != 'ROS_TO_GZ'}
    expected.setdefault('/clock', Clock)
    expected.setdefault('/odom', Odometry)
    expected.setdefault('/joint_states', JointState)
    assert any(typ is PointCloud2 for typ in expected.values()), 'No lidar bridge configured'
    assert sum(typ is Image for typ in expected.values()) >= 4, 'RGB/depth/two stereo streams required'
    assert any(typ is Imu for typ in expected.values()), 'No IMU bridge configured'

    rclpy.init()
    node = rclpy.create_node('indoor_simulation_smoke_test')
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    records = {topic: {'count': 0} for topic in expected}
    errors = {}
    stamps = {}
    clock_values = []
    odom_positions = []
    subscriptions = []
    required_frames = {'base_link', 'base_footprint', 'lidar_link', 'camera_link',
                       'camera_color_optical_frame', 'camera_depth_optical_frame',
                       'camera_infra1_optical_frame', 'camera_infra2_optical_frame',
                       'camera_imu_frame'}

    def callback(topic, typ, msg):
        record = records[topic]
        record['count'] += 1
        if hasattr(msg, 'header'):
            record['frame_id'] = msg.header.frame_id
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            stamps.setdefault(topic, [stamp, stamp])[1] = stamp
        if typ is Clock:
            value = msg.clock.sec + msg.clock.nanosec * 1e-9
            if not clock_values:
                clock_values.extend([value, value])
            clock_values[1] = value
        if typ is Odometry:
            pos = msg.pose.pose.position
            odom_positions[:] = [(pos.x, pos.y)]
            record['child_frame_id'] = msg.child_frame_id
        if record.get('valid'):
            return
        try:
            if hasattr(msg, 'header') and typ is not JointState:
                assert msg.header.frame_id, 'message frame_id is empty'
            if typ in (Image, CameraInfo):
                assert msg.header.frame_id.endswith('_optical_frame'), 'camera frame is not an optical frame'
            if typ is PointCloud2:
                record.update(cloud_stats(msg))
            elif typ is Image:
                record.update(image_stats(msg))
            elif typ is CameraInfo:
                assert msg.width > 0 and msg.height > 0 and msg.k[0] > 0 and msg.k[4] > 0
                record.update(width=msg.width, height=msg.height,
                              fx=msg.k[0], fy=msg.k[4], projection_tx=msg.p[3])
            elif typ is Imu:
                values = (msg.linear_acceleration.x, msg.linear_acceleration.y,
                          msg.linear_acceleration.z, msg.angular_velocity.x,
                          msg.angular_velocity.y, msg.angular_velocity.z)
                assert all(math.isfinite(v) for v in values), 'nonfinite IMU values'
                record['acceleration_m_s2'] = list(values[:3])
            elif typ is JointState:
                assert len(msg.name) >= 2 and len(msg.position) >= 2, 'wheel states missing'
                record['joints'] = list(msg.name)
            elif typ is Odometry:
                assert msg.header.frame_id and msg.child_frame_id, 'odometry frames missing'
                assert all(math.isfinite(v) for v in odom_positions[0]), 'nonfinite odometry'
            record['valid'] = True
            errors.pop(topic, None)
        except (AssertionError, ValueError, struct.error) as exc:
            errors[topic] = str(exc) or 'invalid message fields'

    for topic, typ in expected.items():
        subscriptions.append(node.create_subscription(
            typ, topic, lambda msg, topic=topic, typ=typ: callback(topic, typ, msg),
            qos_profile_sensor_data))
    publisher = node.create_publisher(Twist, '/cmd_vel', 10)
    report = {'ok': False, 'topics': records}
    drive_started = False
    try:
        deadline = time.monotonic() + args.timeout
        missing_tf = []
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            frames = {r.get('frame_id') for r in records.values() if r.get('frame_id')}
            frames.update(required_frames)
            missing_tf = sorted(frame for frame in frames
                                if not buffer.can_transform('odom', frame, Time()))
            ready = all(r.get('valid') and r['count'] >= 2 for r in records.values())
            advanced = bool(clock_values and clock_values[1] > clock_values[0])
            stamps_advanced = all(last > first for first, last in stamps.values())
            if ready and advanced and stamps_advanced and not missing_tf:
                break
        else:
            failures = {topic: errors.get(topic, 'no messages' if r['count'] == 0 else
                                          'need valid, advancing messages')
                        for topic, r in records.items()
                        if not r.get('valid') or r['count'] < 2
                        or (topic in stamps and stamps[topic][1] <= stamps[topic][0])}
            report['failures'] = failures
            report['missing_tf_from_odom'] = missing_tf
            raise RuntimeError('Sensor/TF readiness timed out: ' + json.dumps(failures)
                               + '; missing TF: ' + ', '.join(missing_tf))
        report['clock_advance_s'] = clock_values[1] - clock_values[0]
        report['tf_frames_verified'] = sorted(frames)
        stereo_tf = buffer.lookup_transform('camera_infra1_optical_frame',
                                            'camera_infra2_optical_frame', Time())
        translation = stereo_tf.transform.translation
        baseline = math.sqrt(translation.x**2 + translation.y**2 + translation.z**2)
        assert abs(baseline - 0.05) < 1e-5, f'TF stereo baseline is {baseline}'
        report['stereo_tf_baseline_m'] = baseline
        right_calibration = records['/car/camera/infra2/camera_info']
        calibrated_baseline = -right_calibration['projection_tx'] / right_calibration['fx']
        assert abs(calibrated_baseline - baseline) < 1e-4, 'right stereo CameraInfo does not encode TF baseline'
        report['stereo_calibration_baseline_m'] = calibrated_baseline

        if args.drive:
            drive_started = True
            start = odom_positions[0]
            sim_start = clock_values[1]
            deadline = time.monotonic() + max(20.0, args.timeout)
            command = Twist()
            command.linear.x = 0.15
            last_command = 0.0
            while time.monotonic() < deadline and clock_values[1] - sim_start < 2.0:
                if time.monotonic() - last_command >= 0.1:
                    publisher.publish(command)
                    last_command = time.monotonic()
                rclpy.spin_once(node, timeout_sec=0.05)
            distance = math.dist(start, odom_positions[0])
            report['drive_displacement_m'] = distance
            assert distance > 0.03, f'/cmd_vel did not move car: displacement {distance:.4f} m'
        report['ok'] = True
    except (RuntimeError, AssertionError) as exc:
        report['error'] = str(exc)
    finally:
        if drive_started:
            for _ in range(8):
                publisher.publish(Twist())
                rclpy.spin_once(node, timeout_sec=0.05)
        print(json.dumps(report, indent=2, sort_keys=True))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
        node.destroy_node()
        rclpy.shutdown()
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
