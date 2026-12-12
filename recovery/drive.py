"""The only input to this command source is the isolated simulation clock."""
import csv
from pathlib import Path

import rclpy
from geometry_msgs.msg import Twist
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock


def main():
    rclpy.init()
    node = rclpy.create_node('clock_route')
    pub = node.create_publisher(Twist, '/cmd_vel', 10)
    last_ns = -1

    def clock(msg):
        nonlocal last_ns
        now = msg.clock.sec * 10**9 + msg.clock.nanosec
        if now - last_ns < 50_000_000:
            return
        last_ns = now
        t = now * 1e-9
        endpoints = node.get_subscriptions_info_by_topic('/cmd_vel')
        if not endpoints and t < 5:
            return
        if [(p.node_namespace, p.node_name) for p in endpoints] != [('/', 'go2_bridge')]:
            raise RuntimeError('Expected only the simulation bridge')
        cmd = Twist()
        if 5 <= t < 10:
            cmd.linear.x = 0.30
        if 11 <= t < 18:
            cmd.angular.z = 0.70
        pub.publish(cmd)
        writer.writerow([now, cmd.linear.x, cmd.angular.z])

    node.create_subscription(Clock, '/clock', clock, qos_profile_sensor_data)
    with open('commands.csv', 'x', buffering=1) as output:
        writer = csv.writer(output)
        writer.writerow(['sim_ns', 'vx', 'wz'])
        Path('drive.ready').touch()
        while last_ns < 25_000_000_000:
            rclpy.spin_once(node, timeout_sec=0.2)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
