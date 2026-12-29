#!/usr/bin/env python3
"""Verify RGB-D progress with absent and stalled masks in an isolated ROS graph."""
import argparse
import os
from pathlib import Path
import signal
from subprocess import Popen
from tempfile import TemporaryDirectory
import time

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from relnav_msgs.msg import KeyframeInfo
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import StaticTransformBroadcaster


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('--cache', type=Path, default=Path.home()/'.cache/relnav-dsg')
    args = parser.parse_args()
    os.environ.update(ROS_LOCALHOST_ONLY='1', ROS_DOMAIN_ID='182')
    rclpy.init()
    node = rclpy.create_node('segmentation_outage_fixture')
    rgb_pub = node.create_publisher(Image, '/perception/synced_rgb', 4)
    depth_pub = node.create_publisher(Image, '/perception/synced_depth', 4)
    info_pub = node.create_publisher(CameraInfo, '/test/camera_info', 4)
    odom_pub = node.create_publisher(Odometry, '/relnav/odom_base', 4)
    observed, keys = [], []
    node.create_subscription(Image, '/relnav/online/static_depth', observed.append, 4)
    node.create_subscription(KeyframeInfo, '/relnav/pgo/keyframe_info', keys.append, 4)
    tf = StaticTransformBroadcaster(node)
    ext = TransformStamped()
    ext.header.frame_id, ext.child_frame_id = 'base_link', 'rgb'
    ext.transform.rotation.w = 1.
    tf.sendTransform(ext)
    bridge = CvBridge()
    rgb = bridge.cv2_to_imgmsg(np.zeros((480, 848, 3), np.uint8), 'rgb8')
    depth = bridge.cv2_to_imgmsg(np.full((480, 848), 2., np.float32), '32FC1')
    info = CameraInfo(width=848, height=480, k=[446., 0., 424., 0., 446., 240., 0., 0., 1.])
    info.header.frame_id = 'rgb'
    odom = Odometry(child_frame_id='base_link')
    odom.header.frame_id = 'odom'
    odom.pose.pose.orientation.w = 1.
    rgb.header = depth.header = info.header

    def wait(seconds, predicate):
        end = time.monotonic() + seconds
        while not predicate() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.01)
        assert predicate(), (len(observed), len(keys))

    def inject():
        info.header.stamp = odom.header.stamp = node.get_clock().now().to_msg()
        info_pub.publish(info)
        odom_pub.publish(odom)
        depth_pub.publish(depth)
        rgb_pub.publish(rgb)

    with TemporaryDirectory() as tmp:
        proc = Popen([args.build/'keyframe_bow_node', '--ros-args',
                      '-p', 'mode:=mapping', '-p', 'session_id:=22',
                      '-p', f'vocabulary_path:={args.cache}/ORBvoc.yml.gz',
                      '-p', 'image_topic:=/perception/synced_rgb',
                      '-p', 'depth_topic:=/perception/synced_depth',
                      '-p', 'camera_info_topic:=/test/camera_info',
                      '-p', f'hydra_log_path:={tmp}'])
        try:
            wait(24, lambda: all(p.get_subscription_count() for p in (rgb_pub, depth_pub, info_pub, odom_pub)))
            time.sleep(.25)
            inject()
            wait(3, lambda: len(observed) == 1 and len(keys) == 1)
            mask_pub = node.create_publisher(Image, '/perception/dynamic_mask', 1)
            wait(2, lambda: mask_pub.get_subscription_count())
            time.sleep(.2)
            then = time.monotonic()
            inject()
            wait(2, lambda: len(observed) == 2)
            elapsed = time.monotonic() - then
            assert elapsed >= .14, elapsed
            print(f'No segmentation: one keyframe. Stalled mask: fallback after {elapsed:.3f}s')
            # Force an impossible step, then verify the 30-frame recovery at a
            # fixed position. No movement command is sent in this test.
            node.destroy_publisher(mask_pub)
            odom.pose.pose.position.x = 5.
            inject()
            wait(3, lambda: len(keys) >= 2)
            assert keys[-1].velocity_jump
            for _ in range(29):
                time.sleep(.015)
                odom.header.stamp = node.get_clock().now().to_msg()
                odom_pub.publish(odom)
            # IMU and depth are not required to count clean odometry samples.
            time.sleep(.05)
            inject()
            wait(3, lambda: len(keys) >= 3)
            assert not keys[-1].velocity_jump
            print('Velocity jump rejected, stationary keyframe recovered after 30 odometry samples')
        finally:
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=10)
            node.destroy_node()
            rclpy.try_shutdown()


if __name__ == '__main__':
    main()
