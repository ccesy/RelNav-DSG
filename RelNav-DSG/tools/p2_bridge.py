"""Local FollowPath fault injection. The fake controller never produces velocity commands."""
import argparse
import csv
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import rclpy
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from nav2_msgs.action import FollowPath, Spin
from geometry_msgs.msg import TransformStamped, Point
from nav_msgs.msg import Odometry
from relnav_msgs.msg import ExecutionStatus as Status, LocalizationStatus, TerrainStatus, TopoRoute, TraversabilityGrid
from tf2_msgs.msg import TFMessage
from std_msgs.msg import String


def controller(node):
    starts = node.create_publisher(String, '/p2/events', 10)

    def execute(handle):
        starts.publish(String(data='started'))
        while rclpy.ok() and not handle.is_cancel_requested:
            handle.publish_feedback(FollowPath.Feedback())
            time.sleep(.025)
        if handle.request.path.poses[-1].pose.position.x > 3:
            time.sleep(.9)
        if handle.is_cancel_requested:
            handle.canceled()
        return FollowPath.Result()

    def rotate(handle):
        starts.publish(String(data='spin'))
        while rclpy.ok() and not handle.is_cancel_requested:
            handle.publish_feedback(Spin.Feedback())
            time.sleep(.025)
        if handle.is_cancel_requested:
            handle.canceled()
        return Spin.Result()

    spin_server = ActionServer(node, Spin, '/spin', execute_callback=rotate,
                               cancel_callback=lambda _: CancelResponse.ACCEPT,
                               callback_group=ReentrantCallbackGroup())
    server = ActionServer(node, FollowPath, '/follow_path', execute_callback=execute,
                          cancel_callback=lambda _: CancelResponse.ACCEPT,
                          callback_group=ReentrantCallbackGroup())
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    while not stopping and rclpy.ok():
        executor.spin_once(timeout_sec=.1)
    executor.shutdown()
    spin_server.destroy()
    server.destroy()


def run(node, bridge, output):
    loc = node.create_publisher(LocalizationStatus, '/relnav/localization_status', 1)
    terrain = node.create_publisher(TerrainStatus, '/relnav/terrain_status', 1)
    grid = node.create_publisher(TraversabilityGrid, '/relnav/traversability_grid', 1)
    tf = node.create_publisher(TFMessage, '/tf', 10)
    route = node.create_publisher(TopoRoute, '/relnav/topo_route', 1)
    odom = node.create_publisher(Odometry, '/odom', 10)
    started, events = [], []
    node.create_subscription(String, '/p2/events', lambda msg: started.append(msg.data), 10)
    node.create_subscription(Status, '/relnav/execution_status', lambda m: events.append(
        (m.request_id, m.status, time.monotonic(), m.detail)), 10)
    valid, cliff, speed, session = True, False, 0., 1

    def feed():
        stamp = node.get_clock().now().to_msg()
        transforms = []
        for parent, child in [('map', 'odom'), ('odom', 'base_link')]:
            t = TransformStamped(child_frame_id=child)
            t.header.frame_id, t.header.stamp = parent, stamp
            t.transform.rotation.w = 1.
            transforms.append(t)
        tf.publish(TFMessage(transforms=transforms))
        msg = LocalizationStatus(session_id=session, map_version='test', floor_id='F1',
                                 valid=valid, state=2 if valid else 3)
        msg.header.stamp = stamp
        loc.publish(msg)
        hazard = TerrainStatus(emergency_stop_cliff=cliff)
        hazard.header.stamp = stamp
        terrain.publish(hazard)
        # The bridge requires recent grid observations, including in fault injection.
        support = TraversabilityGrid(width_cells=1, height_cells=1, resolution_m=.04,
                                     valid_forward_range_m=3., emergency_stop_cliff=cliff,
                                     elevation_m=[0.], cost=[.1], gradient_yaw_rad=[0.], anisotropy=[0.])
        support.header.frame_id, support.header.stamp = 'odom', stamp
        grid.publish(support)
        motion = Odometry()
        motion.header.stamp = stamp
        motion.twist.twist.linear.x = speed
        odom.publish(motion)

    node.create_timer(.02, feed)

    def wait(seconds, predicate=None):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.01)
            if predicate and predicate():
                return
        if predicate:
            raise RuntimeError(f'Timed out, last events {events[-6:]}')

    def send(req, action, x=2., z=0., yaw=0.):
        msg = TopoRoute(request_id=req, session_id=session, map_version='test', floor_id='F1',
                        action_type=action, waypoints_map=[Point(x=x,z=z)], place_node_ids=[1])
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.final_goal_pose_map.position.x = x
        msg.final_goal_pose_map.position.z = z
        msg.final_goal_pose_map.orientation.w = math.cos(.5*yaw)
        msg.final_goal_pose_map.orientation.z = math.sin(.5*yaw)
        route.publish(msg)

    def launch_controller():
        return subprocess.Popen([sys.executable, __file__, '--fake-controller'])

    fake = launch_controller()
    proc = subprocess.Popen([bridge, '--ros-args', '-p', 'odom_topic:=/odom'])
    try:
        wait(6, lambda: route.get_subscription_count() >= 1 and node.count_publishers('/p2/events') == 1)
        wait(1.2)
        # Identical XY and heading cannot certify arrival on a different floor.
        send(1000, 0, 0., 3.)
        wait(2., lambda: any(e[:2] == (1000, Status.STATUS_TOPO_BLOCKED) for e in events))
        assert not started and not any(e[:2] == (1000, Status.STATUS_GOAL_REACHED) for e in events)
        send(1001, 0, 0., 0., 1.)
        wait(2., lambda: started == ['spin'])
        send(1002, 2)
        wait(2., lambda: any(e[:2] == (1002, Status.STATUS_IDLE) for e in events))
        print("Wrong-floor rejection and yaw-only Spin cancellation passed", file=sys.stderr)
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow(['scenario', 'injected_odom_mps', 'request_id', 'response', 'response_ms'])
        cases = [(s, k) for s in (.2, .4, .6) for k in ('stop', 'invalid', 'cliff')]
        cases.extend([(.4, 'vio_reset'), (.4, 'delayed_cancel'), (.4, 'server_crash'), (.2, 'after_restart')])
        for i, (speed, case) in enumerate(cases, start=1):
            valid, cliff = True, False
            wait(.2)
            req = i * 2
            count = len(started)
            send(req, 0, 4. if case == 'delayed_cancel' else 2.)
            wait(3, lambda: len(started) > count)
            wait(.10)
            t0 = time.monotonic()
            target = req
            if case == 'invalid':
                valid, expected = False, Status.STATUS_LOCALIZATION_LOST
            elif case == 'vio_reset':
                session += 1
                expected = Status.STATUS_LOCALIZATION_LOST
            elif case == 'cliff':
                cliff, expected = True, Status.STATUS_TERRAIN_HAZARD
            elif case == 'server_crash':
                fake.kill()
                fake.wait()
                expected = Status.STATUS_SYSTEM_FAULT
            else:
                target = req + 1
                send(target, 2)
                expected = Status.STATUS_TIMEOUT if case == 'delayed_cancel' else Status.STATUS_IDLE
            wait(8, lambda: any(e[:2] == (target, expected) for e in events))
            event = next(e for e in events if e[:2] == (target, expected))
            writer.writerow([case, speed, target, event[3], round((event[2]-t0)*1000, 2)])
            output.flush()
            if case == 'server_crash':
                fake = launch_controller()
                wait(2)
                wait(35, lambda: node.count_publishers("/p2/events") == 1)
                wait(.5)
            wait(1.1 if case == 'delayed_cancel' else .25)
            if len(started) != count + 1:
                raise RuntimeError('Unexpected redispatch')
            if case == 'delayed_cancel' and any(e[:2] == (target, Status.STATUS_IDLE) for e in events):
                raise RuntimeError('Timeout also returned IDLE')
    finally:
        for child in (fake, proc):
            child.terminate()
            child.wait(timeout=5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fake-controller', action='store_true')
    parser.add_argument('--bridge', type=Path)
    args = parser.parse_args()
    if os.getenv('ROS_LOCALHOST_ONLY') != '1' or os.getenv('ROS_DOMAIN_ID') != '172':
        parser.error('Use only on localhost in dedicated ROS domain 172')
    rclpy.init(args=[])
    node = rclpy.create_node('p2_fake_controller' if args.fake_controller else 'p2_injector')
    if args.fake_controller:
        controller(node)
    else:
        run(node, args.bridge, sys.stdout)
    node.destroy_node()
    rclpy.try_shutdown()
