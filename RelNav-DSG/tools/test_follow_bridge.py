#!/usr/bin/env python3
"""Exercise the actual follow bridge with an isolated, preemptible FollowPath server."""
import os
from pathlib import Path
import subprocess
import threading
import time

from ament_index_python.packages import get_package_prefix
from geometry_msgs.msg import Pose, TransformStamped, Twist
from nav2_msgs.action import FollowPath
from nav2_msgs.msg import SpeedLimit
from nav_msgs.msg import Odometry
import rclpy
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from relnav_msgs.msg import FollowTrajectory, SemanticGoalConstraint, TerrainStatus, TraversabilityGrid, LocalizationStatus
from tf2_msgs.msg import TFMessage


def run():
    if os.getenv("ROS_LOCALHOST_ONLY") != "1" or os.getenv("ROS_DOMAIN_ID") != "174":
        raise SystemExit("Run only on localhost in isolated ROS_DOMAIN_ID=174")
    rclpy.init()
    node = rclpy.create_node("follow_bridge_injector")
    started, canceled, velocity, limits = [], [], [], []
    end = threading.Event()

    def execute(handle):
        started.append(handle)
        while not end.is_set() and not handle.is_cancel_requested and started[-1] == handle:
            handle.publish_feedback(FollowPath.Feedback())
            time.sleep(.01)
        if handle.is_cancel_requested:
            canceled.append(handle)
            handle.canceled()
        else:
            handle.succeed()  # A newer window preempts this test path.
        return FollowPath.Result()

    server = ActionServer(node, FollowPath, "/follow_path", execute_callback=execute,
                          cancel_callback=lambda _: CancelResponse.ACCEPT,
                          callback_group=ReentrantCallbackGroup())
    node.create_subscription(Twist, "/cmd_vel", lambda m: velocity.append(
        (time.monotonic(), m.linear.x, m.linear.y, m.angular.z)), 10)
    node.create_subscription(SpeedLimit, "/speed_limit", lambda m: limits.append(m.speed_limit), 10)
    tf = node.create_publisher(TFMessage, "/tf", 10)
    odom = node.create_publisher(Odometry, "/odom", 10)
    goal = node.create_publisher(SemanticGoalConstraint, "/relnav/goal_constraint", 1)
    mapped = os.getenv("RELNAV_TEST_MAPPED") == "1"
    locked = not mapped
    alignment = node.create_publisher(LocalizationStatus, "/relnav/localization_status", 1)
    terrain = node.create_publisher(TerrainStatus, "/relnav/terrain_status", 1)
    grid = node.create_publisher(TraversabilityGrid, "/relnav/traversability_grid", 1)
    traj = node.create_publisher(FollowTrajectory, "/relnav/follow_trajectory", 1)
    # Deliberately keep sending controller output after cancellation. Only the
    # bridge may publish cmd_vel. This script never publishes to the robot topic.
    cmd = node.create_publisher(Twist, "/relnav/controller_cmd_vel", 1)
    executor = MultiThreadedExecutor(num_threads=5)
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin)
    thread.start()
    bridge = Path(get_package_prefix("topo_planner_exec")) / "lib/topo_planner_exec/nav2_goal_bridge_node"
    proc = subprocess.Popen([str(bridge), "--ros-args", "-p", "follow_mode:=true",
                             "-p", "gate_controller_output:=true", "-p", "projection_rate_hz:=20.0",
                             "-p", f"require_follow_localization:={str(mapped).lower()}",
                             "-p", "odom_topic:=/odom", "-p", "nominal_speed_mps:=0.8"])
    state = FollowTrajectory.STATE_STABLE
    target_range = 2.5
    distance, cliff, stairs = 5., False, False
    send_grid, motion, session, action = True, True, 41, SemanticGoalConstraint.ACTION_FOLLOW_TARGET

    def feed(seconds, check=None):
        deadline = time.monotonic() + seconds
        counter = 0
        while time.monotonic() < deadline:
            assert proc.poll() is None, "Bridge exited unexpectedly"
            stamp = node.get_clock().now().to_msg()
            transform = TransformStamped(child_frame_id="base_link")
            transform.header.stamp, transform.header.frame_id = stamp, "odom"
            transform.transform.rotation.w = 1.
            tf.publish(TFMessage(transforms=[transform]))
            odom.publish(Odometry(header=transform.header))
            if mapped:
                status = LocalizationStatus(session_id=19, floor_id="F2", map_version="v1",
                                            submap_id="F2", valid=locked, state=2 if locked else 1)
                status.header.frame_id, status.header.stamp = "map", stamp
                alignment.publish(status)
            terrain.publish(TerrainStatus(header=transform.header,
                            terrain_mode=TerrainStatus.TERRAIN_STAIR_UP if stairs else 0))
            if send_grid:
                grid.publish(TraversabilityGrid(header=transform.header, width_cells=1, height_cells=1,
                         resolution_m=.04, elevation_m=[0.], cost=[.1], anisotropy=[0.],
                         gradient_yaw_rad=[0.], valid_forward_range_m=distance, emergency_stop_cliff=cliff))
            if counter % 5 == 0:
                goal.publish(SemanticGoalConstraint(header=transform.header, action_type=action,
                             request_id=41, session_id=41, allow_stair_traversal=True))
            if motion and counter % 4 == 0:
                poses = []
                if state != FollowTrajectory.STATE_LOST_HALT:
                    for i in range(7):
                        p = Pose()
                        p.position.x, p.orientation.w = min(.035 * (i+1), max(0., target_range-1.5)), 1.
                        poses.append(p)
                traj.publish(FollowTrajectory(header=transform.header, session_id=session,
                             est_target_range_m=target_range, tracking_state=state, identity_confidence=.9, poses_odom=poses))
            command = Twist()
            command.linear.x = .9
            command.angular.z = .4
            cmd.publish(command)
            time.sleep(.02)
            if check and check():
                return
            counter += 1
        if check:
            raise RuntimeError(f"Timed out. Started {len(started)}, canceled {len(canceled)}, "
                               f"last commands {velocity[-3:]}, limits {limits[-3:]}")

    def moving(case, expected):
        before = len(started)
        feed(2., lambda: len(started) >= before+3 and velocity and limits and
             abs(velocity[-1][1] - expected) < .002 and abs(limits[-1] - expected) < .002)
        stamps = [h.request.path.header.stamp for h in started[-3:]]
        ns = [s.sec*10**9+s.nanosec for s in stamps]
        assert min(b-a for a, b in zip(ns, ns[1:])) >= 150000000
        request = started[-1].request
        assert request.path.header.frame_id == "odom" and len(request.path.poses) == 8
        assert abs(request.path.poses[-1].pose.position.x - .245) < 1e-5
        print(case, "m/s", round(velocity[-1][1], 3), flush=True)

    def stopped(case, timeout=.20):
        before = len(canceled)
        start = time.monotonic()
        feed(timeout, lambda: len(canceled) > before and velocity[-1][1:] == (0., 0., 0.))
        elapsed = time.monotonic() - start
        old_count, old_commands = len(started), len(velocity)
        feed(.25)
        assert len(started) == old_count and len(velocity) > old_commands
        assert all(v[1:] == (0., 0., 0.) for v in velocity[old_commands:])
        print(case, "cancel + zero command observed in ms", round(1000*elapsed, 1), flush=True)

    try:
        feed(5., lambda: traj.get_subscription_count() == 1 and cmd.get_subscription_count() == 1)
        if mapped:
            feed(.65)
            assert not started, "Ambiguous cold start allowed a follow action"
            locked = True
            moving("verified floor", .8)
            locked = False
            stopped("lost floor lock")
            locked = True
        moving("repeated goal and trajectory", .8)
        stairs, state = True, FollowTrajectory.STATE_OCCLUDED_PREDICTING
        moving("occluded on authorized stairs", .35)
        distance = 1.8
        moving("no artificial 2m cap", .35)
        state, distance = FollowTrajectory.STATE_STABLE, 1.
        moving("braking curve", .33**.5)
        target_range = 1.55
        stopped("standoff hold")
        target_range = 2.5
        moving("target moved away", .33**.5)
        state = FollowTrajectory.STATE_LOST_HALT
        stopped("identity lost")
        state, session = FollowTrajectory.STATE_STABLE, 42
        count = len(started)
        feed(.4)
        assert len(started) == count, "Unbound session accepted"
        session, distance, stairs = 41, 5., False
        moving("reconfirmed identity", .8)
        motion = False
        stopped("trajectory timeout", .42)
        motion = True
        moving("fresh predictions", .8)
        cliff = True
        stopped("cliff")
        cliff = False
        moving("cliff cleared", .8)
        distance = .8
        stopped("low visibility", .42)
        distance = 5.
        moving("visibility recovered", .8)
        send_grid = False
        stopped("grid timeout", .65)
        send_grid = True
        moving("grid resumed", .8)
        action = SemanticGoalConstraint.ACTION_STOP
        stopped("operator stop")
        action = SemanticGoalConstraint.ACTION_FOLLOW_TARGET
        count = len(started)
        feed(.35)
        assert len(started) == count, "Old session rearmed after stop"
    finally:
        end.set()
        proc.terminate()
        proc.wait(timeout=5)
        executor.shutdown()
        thread.join()
        server.destroy()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    run()
