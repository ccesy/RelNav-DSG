#!/usr/bin/env python3
"""验证独立 ROS 仿真域的真实 Twist 输入、关节反馈和指令超时停车。"""
import json
import math
import os
from pathlib import Path
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState


def main():
    if os.environ['ROS_LOCALHOST_ONLY'] != '1' or os.environ['ROS_DOMAIN_ID'] != '166':
        raise RuntimeError("Use the private RI simulation domain")
    rclpy.init()
    node = rclpy.create_node('indoor_ri_probe')
    prefix = '/simulation/ri/'
    commands = node.create_publisher(Twist,prefix+'cmd_vel',1)
    poses, joints = [], []
    node.create_subscription(Odometry,prefix+'odom',poses.append,5)
    node.create_subscription(JointState,prefix+'joint_states',joints.append,5)
    target = Twist()
    target.linear.x=.5
    start = last = None
    deadline = time.monotonic()+45
    while time.monotonic()<deadline:
        rclpy.spin_once(node,timeout_sec=.02)
        if not (poses and joints and commands.get_subscription_count()):
            continue
        p=poses[-1]
        now=p.header.stamp.sec+p.header.stamp.nanosec*1.e-9
        if start is None:
            start=now
        elapsed=now-start
        if 1 <= elapsed < 4 and (last is None or now-last>=.045):
            commands.publish(target)
            last=now
        # 不发送零速，验证输入停止后的仿真时钟看门狗。
        if elapsed>=6.5:
            break
    else:
        raise RuntimeError(f"Bridge timeout with {len(poses)} odometry and {len(joints)} joint messages")
    dx=poses[-1].pose.pose.position.x-poses[0].pose.pose.position.x
    q=poses[-1].pose.pose.orientation
    speed=sum(math.hypot(i.twist.twist.linear.x,i.twist.twist.linear.y) for i in poses[-30:])/30
    expected={f'{leg}_{axis}_joint' for leg in ('FL','FR','RL','RR') for axis in ('hip','thigh','calf')}
    moved=max(abs(x-y) for x,y in zip(joints[0].position,joints[len(joints)//2].position))
    passed=(dx>1. and speed<.1 and q.x*q.x+q.y*q.y<.1 and
            expected==set(joints[-1].name) and moved>.01 and len(poses)>=100)
    report=dict(policy=sys.argv[1],passed=passed,odom_samples=len(poses),joint_samples=len(joints),
                advance_m=dx,final_mean_speed_mps=speed,joint_count=len(joints[-1].name),
                simulation_seconds=elapsed)
    output=Path(__file__).resolve().parents[1]/'results/ros'
    output.mkdir(parents=True,exist_ok=True)
    (output/(sys.argv[1]+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
    node.destroy_node()
    rclpy.shutdown()
    return 0 if passed else 1


if __name__=='__main__':
    raise SystemExit(main())
