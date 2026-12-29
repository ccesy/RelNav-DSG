"""仅在配套 Gazebo 空走廊中发出可复现的建图或观察指令。"""
import argparse
import os
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from relnav_msgs.msg import LocalizationStatus


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('view','collect'))
    args=cli.parse_args()
    if os.environ.get('ROS_LOCALHOST_ONLY')!='1':
        cli.error('Local RI simulation only')
    rclpy.init()
    node=rclpy.create_node('ri_sim_observe')
    cmd=node.create_publisher(Twist,'/cmd_vel',1)
    now=truth=loc=None

    def clock(msg):
        nonlocal now
        now=msg.clock.sec+msg.clock.nanosec*1.e-9

    def odom(msg):
        nonlocal truth
        truth=msg

    def status(msg):
        nonlocal loc
        loc=msg

    node.create_subscription(Clock,'/clock',clock,1)
    node.create_subscription(Odometry,'/simulation/odom',odom,1)
    node.create_subscription(LocalizationStatus,'/relnav/localization_status',status,1)
    deadline=time.monotonic()+90

    def process():
        rclpy.spin_once(node,timeout_sec=.05)
        if time.monotonic()>deadline:
            raise TimeoutError('RI simulation or localization heartbeat unavailable')

    active=False
    try:
        # DDS 的首条图像和节点发现不一定同步，等对应任务的节点进入图后再判断。
        while True:
            process()
            names=set(node.get_node_names())
            ready=(('hydra' in names and loc and loc.valid) if args.action=='collect' else
                   bool(names.intersection({'click_goal','reasoner_bridge_node'})))
            if (now is not None and truth is not None and loc is not None and
                    'ri_bridge' in names and ready and cmd.get_subscription_count()):
                break
        if 'relnav_patrol_node' in names or 'trackwam_follow_node' in names:
            raise RuntimeError('Use only in the RI mapping or idle click/semantic demo')
        if args.action=='collect':
            if 'nav2_goal_bridge_node' in names or 'hydra' not in names:
                raise RuntimeError('Use collect in the manual RI map demo')
            steps=[(.28,.055,9.),(0.,0.,1.),(-.22,-.045,4.),(0.,0.,2.)]
        else:
            if loc.valid:
                print('Already localized')
                return
            if loc.state!=LocalizationStatus.STATE_AMBIGUOUS:
                raise RuntimeError('Wait for the visual localization node to initialize')
            steps=[(0.,.25,1.1),(0.,0.,1.),(0.,-.24,1.08),(0.,0.,1.)]
        # 仅按模拟时钟发送有限时长的速度指令，真值不参与运动计算。
        active=True
        for vx,wz,duration in steps:
            start=now
            last=start-1
            msg=Twist()
            msg.linear.x=vx
            msg.angular.z=wz
            while now-start<duration:
                if now<start or loc.state==LocalizationStatus.STATE_VIO_DEGRADED:
                    raise RuntimeError('Clock reset or degraded odometry')
                if now-last>=.04:
                    cmd.publish(msg)
                    last=now
                process()
        print('Finished',args.action,'localization valid:',loc.valid,loc.reason)
    finally:
        if active and rclpy.ok():
            cmd.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()


if __name__=='__main__':
    main()
