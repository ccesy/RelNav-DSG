#!/usr/bin/env python3
"""Check packed cross-floor planning on an isolated ROS graph with no velocity consumer."""
import argparse
from pathlib import Path
import os
import signal
from subprocess import Popen
from tempfile import TemporaryDirectory
import time

from ament_index_python.packages import get_package_prefix
from geometry_msgs.msg import TransformStamped
import rclpy
from relnav_msgs.msg import ExecutionStatus, LocalizationStatus, SemanticGoalConstraint, TopoRoute
from tf2_ros import TransformBroadcaster
from test_map_maintenance import fixture


def exercise(build, folder):
    fixture(build, folder)
    root = folder/'maps'
    planner = Path(get_package_prefix('topo_planner_exec'))/'lib/topo_planner_exec/topo_planner_node'
    children = []
    node = rclpy.create_node('test_atlas_route')
    poses = TransformBroadcaster(node)
    loc = node.create_publisher(LocalizationStatus, '/relnav/localization_status', 1)
    goals = node.create_publisher(SemanticGoalConstraint, '/relnav/goal_constraint', 5)
    results, routes = [], []
    node.create_subscription(ExecutionStatus, '/relnav/execution_status', results.append, 5)
    node.create_subscription(TopoRoute, '/relnav/topo_route', routes.append, 5)
    pose = TransformStamped(child_frame_id='base_link')
    pose.header.frame_id = 'map'
    pose.transform.translation.x = -.8
    pose.transform.rotation.w = 1.
    status = LocalizationStatus(valid=True, state=2, session_id=32, map_version='v1',
                                floor_id='F1', submap_id='F1')
    try:
        children.append(Popen([build/'keyframe_bow_node', '--ros-args', '-p', 'mode:=localization',
            '-p', f'map_package_root:={root}', '-p', 'session_id:=32',
            '-p', f'vocabulary_path:={Path.home()}/.cache/relnav-dsg/ORBvoc.yml.gz',
            '-p', 'camera_info_topic:=/test/info', '-p', 'depth_topic:=/test/depth']))
        children.append(Popen([planner, '--ros-args', '-p', f'map_package_root:={root}',
                               '-p', 'robot_radius_m:=0.36']))
        def wait(predicate, seconds):
            deadline = time.monotonic()+seconds
            while not predicate() and time.monotonic()<deadline:
                assert all(c.poll() is None for c in children)
                status.header.stamp = node.get_clock().now().to_msg()
                pose.header.stamp = status.header.stamp
                poses.sendTransform(pose)
                loc.publish(status)
                rclpy.spin_once(node, timeout_sec=.03)
            return predicate()

        def request(index, floor):
            g = SemanticGoalConstraint(session_id=32, map_version='v1', request_id=index,
                                       floor_id=floor, submap_id=floor)
            g.header.frame_id = 'map'
            g.header.stamp = node.get_clock().now().to_msg()
            g.goal_pose_map.position.x = 8.
            g.goal_pose_map.position.z = 2.7
            g.goal_pose_map.orientation.w = 1.
            goals.publish(g)

        assert wait(lambda: node.count_publishers('/hydra/backend/dsg') and goals.get_subscription_count(), 30)
        wait(lambda: False, 1.)
        request(1, 'F99')
        assert wait(lambda: any(m.request_id==1 and m.status==ExecutionStatus.STATUS_REJECTED
                                for m in results), 2.), results
        request(2, 'F2')
        assert wait(lambda: any(m.request_id==2 for m in routes), 3.), results
        path = routes[-1]
        assert path.allow_stair_traversal and path.floor_id=='F1' and path.submap_id=='F2', results
        assert abs(path.waypoints_map[-1].z-2.7)<.01 and sum(path.stair_segments)>1
        print('Rejected F99, F1 to F2 route:', len(path.waypoints_map), 'waypoints,',
              sum(path.stair_segments), 'stair waypoints, terminal Z', path.waypoints_map[-1].z)
    finally:
        for child in children:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
            child.wait(timeout=10)
        node.destroy_node()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    args = parser.parse_args()
    os.environ.update(ROS_LOCALHOST_ONLY='1', ROS_DOMAIN_ID='184')
    rclpy.init()
    try:
        with TemporaryDirectory() as tmp:
            exercise(args.build.resolve(), Path(tmp))
    finally:
        rclpy.try_shutdown()
