"""Passive topic recorder. No state or command publication."""
import csv
import json
from pathlib import Path

import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, Imu, JointState
from tf2_msgs.msg import TFMessage


def stamp(t):
    return t.sec * 10**9 + t.nanosec


def vec(v):
    return v.x, v.y, v.z


def main():
    rclpy.init()
    node = rclpy.create_node('passive_yaw')
    streams = {}
    now = 0

    def clock(msg):
        nonlocal now
        now = stamp(msg.clock)
        return [now]

    def pose(p):
        return [*vec(p.position), *vec(p.orientation), p.orientation.w]

    def record(topic, kind, name, fields, convert):
        output = open(name + '.csv', 'x')
        streams[topic] = output
        writer = csv.writer(output)
        writer.writerow(['ns', 'clock_ns'] + fields.split())

        def callback(msg):
            row = convert(msg)
            if row:
                writer.writerow([row[0], now, *row[1:]])

        node.create_subscription(kind, topic, callback, QoSProfile(
            depth=10 if kind is Image else 500, reliability=ReliabilityPolicy.BEST_EFFORT))

    record('/clock', Clock, 'clock', '', clock)
    record('/go2/camera/imu', Imu, 'imu', 'wx wy wz ax ay az',
           lambda m: [stamp(m.header.stamp), *vec(m.angular_velocity), *vec(m.linear_acceleration)])
    for i in (1, 2):
        record(f'/go2/camera/infra{i}/image_raw', Image, f'eye{i}', 'width height',
               lambda m: [stamp(m.header.stamp), m.width, m.height])
    record('/joint_states', JointState, 'joints', 'count min_q max_q q_norm2',
           lambda m: [stamp(m.header.stamp), len(m.position), min(m.position), max(m.position),
                      sum(q*q for q in m.position)] if m.position else None)
    for topic, name in [('/simulation/odom', 'truth'), ('/ov_msckf/odom_base', 'odom')]:
        record(topic, Odometry, name, 'px py pz qx qy qz qw vx vy vz wx wy wz',
               lambda m: [stamp(m.header.stamp), *pose(m.pose.pose),
                          *vec(m.twist.twist.linear), *vec(m.twist.twist.angular)])

    def odom_tf(msg):
        for tf in msg.transforms:
            if tf.header.frame_id == 'odom' and tf.child_frame_id == 'base_link':
                return [stamp(tf.header.stamp), *vec(tf.transform.translation),
                        *vec(tf.transform.rotation), tf.transform.rotation.w]

    record('/tf', TFMessage, 'tf', 'px py pz qx qy qz qw', odom_tf)
    sensors = ('/go2/camera/imu', '/go2/camera/infra1/image_raw', '/go2/camera/infra2/image_raw')
    while not all(any(s.node_name == 'ov_msckf' for s in node.get_subscriptions_info_by_topic(t))
                  for t in sensors):
        rclpy.spin_once(node, timeout_sec=0.1)
    if node.count_subscribers('/cmd_vel') or any(node.count_publishers(t) for t in sensors):
        raise RuntimeError('External controller or sensor in sandbox')
    Path('observe.ready').touch()
    last = -1
    while not Path('finish').exists():
        rclpy.spin_once(node, timeout_sec=0.1)
        if now // 10**9 <= last:
            continue
        last = now // 10**9
        for output in streams.values():
            output.flush()
        if last in (3, 7, 14, 21):
            graph = {topic: {direction: [p.node_namespace.rstrip('/') + '/' + p.node_name
                                         for p in query(topic)]
                             for direction, query in [('pub', node.get_publishers_info_by_topic),
                                                      ('sub', node.get_subscriptions_info_by_topic)]}
                     for topic in [*streams, '/cmd_vel', '/simulation/tf']}
            Path(f'graph_{last}.json').write_text(json.dumps(graph, indent=2))
        print(last, flush=True)
    for output in streams.values():
        output.close()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
