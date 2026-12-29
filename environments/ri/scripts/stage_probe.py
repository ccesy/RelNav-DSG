#!/usr/bin/env python3
"""从 ROS 2 观测 RI 全栈运行状态，可选在隔离仿真中发送一次前方点击目标。"""
import argparse
from collections import Counter, deque
import json
import math
import os
from pathlib import Path
import time

import rclpy
from action_msgs.msg import GoalStatusArray
from geometry_msgs.msg import PoseArray, PoseStamped, Twist
from hydra_msgs.msg import DsgUpdate
from nav_msgs.msg import Odometry, Path as OdomPath
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from rclpy.time import Time
from relnav_msgs.msg import (ExecutionStatus, FollowTrajectory, KeyframeInfo, LocalizationStatus,
                             SemanticGoalConstraint, TopoRoute, TraversabilityGrid)
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Imu, PointCloud
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, TransformException, TransformListener


def stamp(t):
    return t.sec+t.nanosec*1.e-9


def xyz(p):
    return [round(x, 5) for x in (p.x, p.y, p.z)]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--seconds', type=float, default=60., help='Wall clock observation window')
    cli.add_argument('--localization', action='store_true', help='Label a localization-only run')
    cli.add_argument('--click', type=float, help='Send one virtual RViz goal at this forward distance (m)')
    args = cli.parse_args()
    if args.click is not None and (os.environ.get('ROS_LOCALHOST_ONLY') != '1' or not 0 < args.click <= 3):
        cli.error('Use --click in a localhost-only simulation domain with distance in (0, 3] m')
    if not (0 < args.seconds <= 3600):
        cli.error('Expected a wall-clock limit in (0, 3600] s')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = rclpy.create_node('ri_stage_probe', cli_args=['--ros-args', '-p', 'use_sim_time:=true'])
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    click = node.create_publisher(PoseStamped, '/goal_pose', 1) if args.click else None
    counts, states, follow, commands = Counter(), Counter(), Counter(), Counter()
    nav_states = Counter()
    events = deque(maxlen=80)
    report = dict(counts=counts, localization_states=states, follow_states=follow, commands=commands,
                  localization_run=args.localization, follow_path_status=nav_states,
                  first={}, latest={}, tf={}, clicked=None, requested_distance_m=args.click)
    loc = None

    def receive(name, msg):
        nonlocal loc
        counts[name] += 1
        if name == '/clock':
            report.setdefault('start_sim_s', stamp(msg.clock))
            report['sim_s'] = stamp(msg.clock)
        elif name in ('/relnav/odom_base', '/simulation/odom'):
            point = xyz(msg.pose.pose.position)
            report['first'].setdefault(name, point)
            report['latest'][name] = point
        elif name == '/relnav/localization_status':
            loc = msg
            states[str(loc.state)] += 1
            counts['valid_localization'] += int(loc.valid)
            report['localization'] = dict(valid=loc.valid, state=loc.state, reason=loc.reason,
                                          map_version=loc.map_version, floor=loc.floor_id,
                                          submap=loc.submap_id, session=loc.session_id)
        elif name == '/relnav/traversability_grid':
            counts['cliff'] += int(msg.emergency_stop_cliff)
            report['range_m'] = msg.valid_forward_range_m
        elif name == '/relnav/localization_degraded':
            report['degraded'] = msg.data
        elif name == '/relnav/pgo/camera_poses':
            report['pgo_poses'] = len(msg.poses)
        elif name == '/follow_path/_action/status':
            if msg.status_list:
                nav_states[str(msg.status_list[-1].status)] += 1
        elif name == '/relnav/local_odom_plan':
            report['local_plan_points'] = len(msg.poses)
        elif name in ('/cmd_vel', '/relnav/controller_cmd_vel'):
            if math.hypot(msg.linear.x, msg.linear.y)+abs(msg.angular.z) > .001:
                commands[name] += 1
        elif name == '/relnav/execution_status':
            if not events or (events[-1]['id'], events[-1]['status']) != (msg.request_id, msg.status):
                events.append(dict(t=stamp(msg.header.stamp), id=msg.request_id, status=msg.status,
                                   detail=msg.detail))
        elif name == '/relnav/goal_constraint':
            report['goal'] = dict(id=msg.request_id, action=msg.action_type,
                                  xyz=xyz(msg.goal_pose_map.position), reason=msg.reason_summary)
        elif name == '/relnav/topo_route':
            report['route'] = dict(id=msg.request_id, waypoints=len(msg.waypoints_map),
                                   length=msg.total_length_m)
        elif name == '/relnav/follow_trajectory':
            follow[str(msg.tracking_state)] += 1
        elif name == '/hydra/backend/dsg':
            report['dsg_bytes'] = len(msg.layer_contents)

    # 大幅相机数据仅计数，避免拷贝像素进入 Python 算法路径。
    topics = {'/clock': Clock, '/simulation/odom': Odometry, '/relnav/odom_base': Odometry,
              '/relnav/localization_status': LocalizationStatus, '/relnav/pgo/keyframe_info': KeyframeInfo,
              '/relnav/pgo/camera_poses': PoseArray, '/relnav/localization_degraded': Bool,
              '/follow_path/_action/status': GoalStatusArray, '/relnav/local_odom_plan': OdomPath,
              '/hydra/backend/dsg': DsgUpdate, '/relnav/online/dsg': DsgUpdate,
              '/relnav/traversability_grid': TraversabilityGrid,
              '/relnav/controller_cmd_vel': Twist, '/cmd_vel': Twist, '/relnav/instruction': String,
              '/relnav/goal_constraint': SemanticGoalConstraint, '/relnav/topo_route': TopoRoute,
              '/relnav/execution_status': ExecutionStatus, '/relnav/follow_trajectory': FollowTrajectory,
              '/go2/camera/imu': Imu, '/go2/camera/color/camera_info': CameraInfo,
              '/perception/person_boxes': PointCloud}
    for suffix in ('color/image_raw', 'depth/image_rect_raw', 'infra1/image_raw', 'infra2/image_raw'):
        topics['/go2/camera/'+suffix] = Image
    for suffix in ('synced_rgb', 'synced_depth', 'dynamic_person_mask'):
        topics['/perception/'+suffix] = Image
    for name, cls in topics.items():
        qos = qos_profile_sensor_data
        # 建图和定位均由规划器订阅已校正的持久快照。在线原始 DSG 仅计数。
        if name in ('/hydra/backend/dsg', '/relnav/localization_degraded', '/follow_path/_action/status'):
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(cls, name, lambda m, key=name: receive(key, m), qos,
                                 raw=cls in (Image, Imu, CameraInfo, PointCloud) or name == '/relnav/online/dsg')

    def inspect():
        current = report.get('sim_s', 0.)
        report['nodes'] = sorted(node.get_node_names())
        report['services'] = sorted(s for s, _ in node.get_service_names_and_types()
                                    if s.startswith(('/relnav', '/trackwam', '/keyframe'))
                                    and 'parameter' not in s)
        for parent, child in [('map', 'odom'), ('odom', 'base_link'),
                              ('base_link', 'camera_infra1_optical_frame'),
                              ('base_link', 'camera_color_optical_frame')]:
            report['tf'][parent+'->'+child] = buffer.can_transform(parent, child, Time())
        # 仿真真值只用于确认已连接仿真器及事后统计。目标位置完全来自估计地图 TF。
        if (not click or report['clicked'] or not click.get_subscription_count() or
                not counts['/simulation/odom'] or not counts['/clock'] or not report.get('dsg_bytes') or
                not loc or not loc.valid or not 0 <= current-stamp(loc.header.stamp) <= .5):
            return
        try:
            tf = buffer.lookup_transform('map', 'base_link', Time())
        except TransformException:
            return
        p, q = tf.transform.translation, tf.transform.rotation
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        msg = PoseStamped()
        msg.header = tf.header
        msg.pose.position.x = p.x+args.click*math.cos(yaw)
        msg.pose.position.y = p.y+args.click*math.sin(yaw)
        msg.pose.position.z = p.z
        msg.pose.orientation.z, msg.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
        click.publish(msg)
        report['clicked'] = dict(sim_s=current, xyz=xyz(msg.pose.position),
                                 estimated_start=xyz(p), truth_start=report['latest']['/simulation/odom'])
        print('Published simulated goal', report['clicked'], flush=True)

    start = check = time.monotonic()
    try:
        while time.monotonic()-start < args.seconds:
            rclpy.spin_once(node, timeout_sec=.1)
            if time.monotonic() >= check:
                inspect()
                report.update(events=list(events), wall_s=round(time.monotonic()-start, 3))
                tmp = args.output.with_suffix('.json.tmp')
                tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
                tmp.replace(args.output)
                check = time.monotonic()+.5
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
