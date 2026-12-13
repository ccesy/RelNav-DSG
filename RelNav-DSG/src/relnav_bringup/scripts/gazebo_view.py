#!/usr/bin/python3
"""Expose a frozen, simulation-aligned RViz reference without changing localization."""
from collections import deque
from math import atan2, cos, degrees, sin

import rclpy
from rclpy.executors import ExternalShutdownException
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformException, TransformListener


def yaw(q):
    return atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))


def view_transform(estimate, truth):
    # Both reference frames have gravity-aligned Z. Align the heading and
    # origin once, leaving attitude errors and subsequent VIO drift visible.
    angle = yaw(estimate.rotation) - yaw(truth.orientation)
    transform = TransformStamped()
    transform.header.frame_id = 'map'
    transform.child_frame_id = 'gazebo_view'
    rotation = transform.transform.rotation
    rotation.z, rotation.w = sin(angle / 2), cos(angle / 2)
    offset = transform.transform.translation
    p, t = truth.position, estimate.translation
    offset.x = t.x - cos(angle) * p.x + sin(angle) * p.y
    offset.y = t.y - sin(angle) * p.x - cos(angle) * p.y
    offset.z = t.z - p.z
    return transform


class GazeboView(Node):
    def __init__(self):
        super().__init__('gazebo_view')
        self.broadcaster = StaticTransformBroadcaster(self)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.samples = deque(maxlen=512)
        self.odom = self.create_subscription(
            Odometry, '/simulation/odom', self.samples.append, qos_profile_sensor_data)
        self.timer = self.create_timer(0.1, self.align)

    def align(self):
        try:
            latest = self.buffer.lookup_transform('map', 'base_link', Time())
        except TransformException:
            return
        limit = Time.from_msg(latest.header.stamp)
        # TF often lags simulation odometry. Never mix two timestamps.
        while self.samples:
            sample = self.samples[0]
            stamp = Time.from_msg(sample.header.stamp)
            if stamp > limit:
                return
            self.samples.popleft()
            if not stamp.nanoseconds or sample.child_frame_id != 'base_link':
                continue
            try:
                pose = self.buffer.lookup_transform('map', 'base_link', stamp)
            except TransformException:
                continue
            view = view_transform(pose.transform, sample.pose.pose)
            view.header.stamp = sample.header.stamp
            self.broadcaster.sendTransform(view)
            self.get_logger().info(
                f'RViz Fixed Frame = gazebo_view (yaw {degrees(yaw(view.transform.rotation)):.1f}°)')
            self.timer.cancel()
            self.destroy_subscription(self.odom)
            self.listener.unregister()
            self.samples.clear()
            return


if __name__ == '__main__':
    rclpy.init()
    node = GazeboView()
    try:
        rclpy.spin(node)  # Retain transient-local /tf_static for late RViz subscribers.
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
