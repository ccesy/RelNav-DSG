#!/usr/bin/env python3
"""Publish Go2 body odometry from rectified stereo with optional synchronized IMU."""
from collections import deque
from pathlib import Path

import cuvslam

import cv2
import message_filters
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, Imu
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


def body_covariance(raw, base_from_left, body):
    """Transport fixed-axis XYZ/RPY errors to the moving body origin in odom."""
    # Absence is supported by the stereo kinematic floor. An invalid posterior
    # must remain visible to both high-rate OdometryHealth subscribers.
    if raw is None:
        return [0.] * 36
    try:
        cov = np.asarray(raw, dtype=float)
        if cov.size == 0:
            return [0.] * 36
        cov = cov.reshape(6, 6)
        cov = (cov + cov.T) * .5
        if (not np.isfinite(cov).all() or np.any(cov.diagonal() >= 1e3)
                or np.linalg.eigvalsh(cov)[0] < -1e-8):
            raise ValueError('Invalid stereo covariance')
    except (ValueError, TypeError, np.linalg.LinAlgError):
        return (1e3 * np.eye(6)).ravel().tolist()
    r = base_from_left[:3, :3]
    x, y, z = body[:3, :3] @ base_from_left[:3, 3]
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    jac = np.block([[r, skew @ r], [np.zeros((3, 3)), r]])
    return (jac @ cov @ jac.T).ravel().tolist()


class StereoOdometry(Node):
    def __init__(self):
        super().__init__('cuvslam_odom')
        config = Path(get_package_share_directory('relnav_bringup')) / 'config'
        camchain = self.declare_parameter('camchain_path', str(config / 'go2_camchain.yaml')).value
        imu_xyz = self.declare_parameter('T_base_imu_xyz_m', [.327, 0., .055]).value
        pitch = self.declare_parameter('T_base_imu_pitch_rad', float(np.deg2rad(15))).value
        inertial = self.declare_parameter('inertial', False).value
        imu_config = self.declare_parameter('imu_calibration_path', str(config / 'go2_imu.yaml')).value
        self.tracker, self.base_from_left = setup(config, inertial=inertial, camchain=camchain,
                                                 imu_xyz=imu_xyz, pitch_rad=pitch, imu_config=imu_config)
        self.imu = deque(maxlen=500)
        self.await_gravity = inertial
        self.last_input_ns = -1
        cameras = load(config, camchain)
        self.resolution = cameras['cam0']['resolution']
        baseline = float((np.linalg.inv(np.array(cameras['cam0']['T_imu_cam'], dtype=float))
                          @ np.array(cameras['cam1']['T_imu_cam'], dtype=float))[0, 3])
        imu_desc = ''
        if inertial:
            info = load(config, imu_config)['imu0']
            topic = self.declare_parameter('imu_topic', info['rostopic']).value
            # Retain IMU bursts while the single-threaded executor runs stereo tracking.
            self.create_subscription(
                Imu, topic, self.on_imu,
                QoSProfile(depth=100, reliability=ReliabilityPolicy.BEST_EFFORT))
            imu_desc = f" imu={topic}@{info['update_rate']}Hz"
        self.get_logger().info(
            f"cuVSLAM start: mode={'inertial' if inertial else 'stereo'} "
            f"stereo={self.resolution[0]}x{self.resolution[1]} baseline={baseline:.4f}m "
            f"pitch={np.rad2deg(pitch):.1f}deg{imu_desc}")
        self.left_from_base = np.linalg.inv(self.base_from_left)
        self.previous = None
        self.broadcaster = TransformBroadcaster(self)
        self.odometry = self.create_publisher(Odometry, '/relnav/odom_base', 10)
        inputs = [message_filters.Subscriber(self, Image, cameras[name]['rostopic'],
                                              qos_profile=qos_profile_sensor_data)
                  for name in ('cam0', 'cam1')]
        self.stereo = message_filters.TimeSynchronizer(inputs, qos_profile_sensor_data.depth)
        self.stereo.registerCallback(self.track)

    def on_imu(self, msg):
        # Submit on the stereo callback only. The tracker requires monotonically
        # ordered timestamps even when the image and IMU queues interleave.
        t = Time.from_msg(msg.header.stamp).nanoseconds
        if t <= self.last_input_ns or (self.imu and t <= self.imu[-1][0]):
            return
        a, w = msg.linear_acceleration, msg.angular_velocity
        if np.isfinite([a.x, a.y, a.z, w.x, w.y, w.z]).all():
            self.imu.append((t, cuvslam.ImuMeasurement(timestamp_ns=t,
                linear_accelerations=[a.x, a.y, a.z], angular_velocities=[w.x, w.y, w.z])))

    def track(self, left, right):
        stamp_ns = Time.from_msg(left.header.stamp).nanoseconds
        if any([im.width, im.height] != self.resolution for im in (left, right)):
            self.get_logger().error('Stereo size does not match camchain', throttle_duration_sec=2.)
            return
        if stamp_ns <= self.last_input_ns:
            return
        while self.imu and self.imu[0][0] <= stamp_ns:
            _, measurement = self.imu.popleft()
            self.tracker.register_imu_measurement(0, measurement)
        self.last_input_ns = stamp_ns
        odom, _ = self.tracker.track(stamp_ns, [mono(left), mono(right)])
        if self.await_gravity:
            gravity = self.tracker.get_last_gravity()
            if gravity is not None and np.isfinite(gravity).all() and np.linalg.norm(gravity) > 0:
                self.get_logger().info(
                    f'cuVSLAM gravity initialized in rig frame (m/s^2): [{gravity[0]:.3f}, {gravity[1]:.3f}, {gravity[2]:.3f}]')
                self.await_gravity = False
        if odom.world_from_rig is None:
            self.get_logger().warning(f'Stereo tracking lost at {stamp_ns}')
            return
        # Never inject a malformed pose into TF. Withhold the transform so the
        # odometry stream watchdog can also detect sustained frontend failure.
        try:
            body = body_pose(odom.world_from_rig.pose, self.base_from_left, self.left_from_base)
            if not np.isfinite(body).all():
                raise ValueError('Nonfinite pose')
        except ValueError as exc:
            self.previous = None
            self.get_logger().warning(f'Invalid stereo pose at {stamp_ns} ({exc})')
            return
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
        msg.pose.covariance = body_covariance(
            getattr(odom.world_from_rig, 'covariance_xyz_rpy', None), self.base_from_left, body)
        if any(not np.isfinite(v) or v >= 1e3 or v < 0 for v in msg.pose.covariance[::7]):
            # Publish the fault even when there is no valid TF for this exposure.
            self.previous = None
            self.odometry.publish(msg)
            return
        # Odometry twists use the child frame.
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
        self.previous = (stamp_ns, body)
        self.broadcaster.sendTransform(transform)
        self.odometry.publish(msg)


def main():
    rclpy.init()
    node = StereoOdometry()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        # A shutdown signal can invalidate a subscription while Humble takes IMU data.
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
