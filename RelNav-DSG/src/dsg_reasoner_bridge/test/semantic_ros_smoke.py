#!/usr/bin/env python3
"""Isolated smoke test with real KeyframeBow, PGO, local LLM, reasoner and PCT. No controller."""
import argparse
import hashlib
import os
from pathlib import Path
import signal
from subprocess import Popen, run
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_prefix
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from hydra_msgs.msg import DsgUpdate
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, DurabilityPolicy
from relnav_msgs.msg import LocalizationStatus, SemanticGoalConstraint, TopoRoute, ExecutionStatus
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, String
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster


def digest(root):
    return {file.relative_to(root): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in root.rglob('*') if file.is_file()}


def exercise(upper=False):
    rclpy.init()
    node = rclpy.create_node('semantic_fixture_driver')
    graph, status, goals, routes = [], [], [], []
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(DsgUpdate, '/hydra/backend/dsg', graph.append, latched)
    node.create_subscription(LocalizationStatus, '/relnav/localization_status', status.append, 1)
    node.create_subscription(SemanticGoalConstraint, '/relnav/goal_constraint', goals.append, 1)
    node.create_subscription(TopoRoute, '/relnav/topo_route', routes.append, 1)
    node.create_subscription(ExecutionStatus, '/relnav/execution_status', lambda msg: print(msg.detail), 5)
    command = node.create_publisher(String, '/relnav/instruction', 1)
    image = node.create_publisher(Image, '/perception/synced_rgb', 3)
    depth = node.create_publisher(Image, '/perception/synced_depth', 3)
    camera = node.create_publisher(CameraInfo, '/test/camera_info', 3)
    # Keep the initial fixture TF-only. After routing, inject a single
    # covariance fault while no further RGB-D observations are published.
    alignment, degraded = [], []
    node.create_subscription(LocalizationStatus, '/relnav/map_alignment', alignment.append, 5)
    node.create_subscription(Bool, '/relnav/localization_degraded', degraded.append, 5)
    vio = node.create_publisher(Odometry, '/relnav/odom_base', 5)
    odom = TransformBroadcaster(node)
    static = StaticTransformBroadcaster(node)
    body = TransformStamped()
    body.header.frame_id = 'odom'
    body.child_frame_id = 'base_link'
    body.transform.rotation.w = 1.
    sensor = TransformStamped()
    sensor.header.frame_id = 'base_link'
    sensor.child_frame_id = 'rgb'
    sensor.transform.rotation.w = 1.
    static.sendTransform(sensor)
    bridge = CvBridge()
    gray = np.full((480, 848), 255, np.uint8)
    gray[162:302, 360:500] = cv2.aruco.drawMarker(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), 101, 140)
    color = bridge.cv2_to_imgmsg(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), 'rgb8')
    meters = bridge.cv2_to_imgmsg(np.full(gray.shape, 2., np.float32), '32FC1')
    info = CameraInfo(width=848, height=480, k=[446., 0., 424., 0., 446., 240., 0., 0., 1.])
    info.header.frame_id = 'rgb'
    color.header = meters.header = info.header
    start = time.monotonic()
    next_image = 0.
    sent = False
    while time.monotonic() - start < 35 and not routes:
        body.header.stamp = node.get_clock().now().to_msg()
        odom.sendTransform(body)
        if time.monotonic() >= next_image:
            info.header.stamp = body.header.stamp
            camera.publish(info)
            image.publish(color)
            depth.publish(meters)
            next_image = time.monotonic() + .15
        if graph and status and status[-1].valid and command.get_subscription_count() and not sent:
            print('Static DSG bytes', len(graph[-1].layer_contents), status[-1].reason)
            command.publish(String(data='去二楼椅子旁边' if upper else '去椅子旁边'))
            sent = True
        rclpy.spin_once(node, timeout_sec=.02)
    assert graph and status and status[-1].valid, status[-1] if status else 'No PGO status'
    assert goals and goals[-1].action_type == SemanticGoalConstraint.ACTION_GOTO_PLACE, goals
    assert routes and routes[-1].waypoints_map and routes[-1].submap_id == ('F2' if upper else 'F1'), routes
    if upper:
        assert goals[-1].floor_id=='F2' and routes[-1].floor_id=='F1'
        assert routes[-1].allow_stair_traversal and abs(routes[-1].waypoints_map[-1].z-2.7)<.01
    print('Goal', goals[-1].reason_summary, goals[-1].goal_pose_map.position)
    print('PCT waypoints', len(routes[-1].waypoints_map), 'length', routes[-1].total_length_m)
    assert vio.get_subscription_count() >= 2
    bad = Odometry()
    bad.header.frame_id, bad.child_frame_id = 'odom', 'base_link'
    bad.header.stamp = node.get_clock().now().to_msg()
    bad.pose.pose.orientation.w = 1.
    bad.pose.covariance[0] = 1e3
    vio.publish(bad)
    until = time.monotonic() + 2.
    while time.monotonic() < until:
        rclpy.spin_once(node, timeout_sec=.02)
        if (alignment and alignment[-1].state == LocalizationStatus.STATE_VIO_DEGRADED
                and status[-1].state == LocalizationStatus.STATE_VIO_DEGRADED
                and degraded and degraded[-1].data):
            break
    assert alignment and alignment[-1].header.stamp == bad.header.stamp
    assert not alignment[-1].valid and alignment[-1].state == LocalizationStatus.STATE_VIO_DEGRADED
    assert not status[-1].valid and status[-1].state == LocalizationStatus.STATE_VIO_DEGRADED
    assert degraded and degraded[-1].data
    node.destroy_node()
    rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('--upper', action='store_true', help='Place the only chair on F2')
    parser.add_argument('--endpoint', default='http://127.0.0.1:18086/v1/chat/completions')
    parser.add_argument('--cache', type=Path, default=Path.home() / '.cache/relnav-dsg')
    args = parser.parse_args()
    src = Path(__file__).resolve().parents[1]
    os.environ.update(ROS_DOMAIN_ID='167', ROS_LOCALHOST_ONLY='1')
    processes = []

    def launch(binary, **params):
        options = [item for key, value in params.items() for item in ('-p', f'{key}:={value}')]
        processes.append(Popen([binary, '--ros-args', *options]))

    with TemporaryDirectory(prefix='relnav_semantic_') as tmp:
        root = Path(tmp) / 'map'
        run([args.build / 'semantic_fixture', root, *(['--upper'] if args.upper else [])], check=True)
        before = digest(root)
        try:
            launch(args.build / 'keyframe_bow_node', mode='localization', session_id=33, map_package_root=root,
                   vocabulary_path=args.cache / 'ORBvoc.yml.gz', image_topic='/perception/synced_rgb',
                   depth_topic='/perception/synced_depth', camera_info_topic='/test/camera_info',
                   dino_engine_path=args.cache / 'dinov2.engine', salad_engine_path=args.cache / 'salad.engine',
                   plnet_engine_path=args.cache / 'plnet.engine')
            launch(Path(get_package_prefix('relnav_pgo')) / 'lib/relnav_pgo/relnav_pgo_node',
                   mode='localization', session_id=33, map_version='semantic_smoke', floor_id='F1')
            launch(Path(get_package_prefix('topo_planner_exec')) / 'lib/topo_planner_exec/topo_planner_node',
                   map_package_root=root)
            launch(args.build / 'reasoner_bridge_node', endpoint_url=args.endpoint,
                   label_space_yaml=src.parent / 'trt_semseg_ros/config/label_space.yaml',
                   schema_and_prompt_yaml=src / 'config/schema_and_prompt.yaml')
            exercise(args.upper)
        finally:
            for proc in processes:
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
            for proc in processes:
                try:
                    proc.wait(timeout=5)
                except TimeoutError:
                    proc.kill()
            assert before == digest(root), 'Read-only map was changed'
            print('Unchanged files', len(before))


if __name__ == '__main__':
    main()
