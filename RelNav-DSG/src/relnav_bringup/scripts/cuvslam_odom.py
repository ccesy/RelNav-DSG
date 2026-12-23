#!/usr/bin/env python3
"""Publish Go2 body odometry from rectified stereo only."""
from pathlib import Path

import cv2
import message_filters
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image
from tf2_ros import TransformBroadcaster

from go2_stereo import body_pose, load, setup


def mono(image):
    if image.encoding in ('rgb8', 'bgr8'):
        pixels = np.ndarray((image.height, image.width, 3), np.uint8, image.data, strides=(image.step, 3, 1))
        return cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY if image.encoding == 'rgb8' else cv2.COLOR_BGR2GRAY)
    if image.encoding not in ('mono8', '8UC1'):
        raise ValueError(f'Unexpected infrared encoding {image.encoding}')
    return np.ascontiguousarray(np.ndarray((image.height, image.width), np.uint8, image.data,
                                           strides=(image.step, 1)))


class StereoOdometry(Node):
    def __init__(self):
        super().__init__('cuvslam_odom')
        config = Path(get_package_share_directory('relnav_bringup')) / 'config'
        self.tracker, self.base_from_left = setup(config, inertial=False)
        self.left_from_base = np.linalg.inv(self.base_from_left)
        self.previous = None
        self.broadcaster = TransformBroadcaster(self)
        self.odometry = self.create_publisher(Odometry, '/ov_msckf/odom_base', 10)
        cameras = load(config, 'go2_camchain.yaml')
        inputs = [message_filters.Subscriber(self, Image, cameras[name]['rostopic'],
                                              qos_profile=qos_profile_sensor_data)
                  for name in ('cam0', 'cam1')]
        self.stereo = message_filters.TimeSynchronizer(inputs, qos_profile_sensor_data.depth)
        self.stereo.registerCallback(self.track)

    def track(self, left, right):
        stamp_ns = Time.from_msg(left.header.stamp).nanoseconds
        odom, _ = self.tracker.track(stamp_ns, [mono(left), mono(right)])
        if odom.world_from_rig is None:
            self.get_logger().warning(f'Stereo tracking lost at {stamp_ns}')
            return
        body = body_pose(odom.world_from_rig.pose, self.base_from_left, self.left_from_base)
        transform = TransformStamped(child_frame_id='base_link')
        transform.header.frame_id = 'odom'
        transform.header.stamp = left.header.stamp
        t = transform.transform.translation
        t.x, t.y, t.z = body[:3, 3].tolist()
        q = transform.transform.rotation
        q.x, q.y, q.z, q.w = Rotation.from_matrix(body[:3, :3]).as_quat().tolist()
        msg = Odometry(header=transform.header, child_frame_id=transform.child_frame_id)
        msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z = t.x, t.y, t.z
        msg.pose.pose.orientation = q
        # Odometry twists use the child frame. Zero covariance selects the kinematic floor.
        if self.previous is not None:
            last_ns, last = self.previous
            dt = (stamp_ns - last_ns) * 1e-9
            if dt > 0:
                current_from_odom = body[:3, :3].T
                v = current_from_odom @ (body[:3, 3] - last[:3, 3]) / dt
                w = -Rotation.from_matrix(current_from_odom @ last[:3, :3]).as_rotvec() / dt
                linear, angular = msg.twist.twist.linear, msg.twist.twist.angular
                linear.x, linear.y, linear.z = v.tolist()
                angular.x, angular.y, angular.z = w.tolist()
            elif dt < 0:
                self.get_logger().warning(f'Non-monotonic stereo timestamp: {stamp_ns} < {last_ns}')
        self.previous = (stamp_ns, body)
        self.broadcaster.sendTransform(transform)
        self.odometry.publish(msg)


def main():
    rclpy.init()
    node = StereoOdometry()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        return
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
