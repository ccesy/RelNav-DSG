"""Measure the simulation clock against wall time in the current ROS domain."""
from time import monotonic

import rclpy
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock


def main():
    rclpy.init()
    node = rclpy.create_node('relnav_measure_rtf')
    first = last = None

    def clock(msg):
        nonlocal first, last
        sample = (monotonic(), msg.clock.sec + msg.clock.nanosec * 1e-9)
        if not first or sample[1] < last[1]:
            first = sample
        last = sample

    node.create_subscription(Clock, '/clock', clock, qos_profile_sensor_data)
    deadline = monotonic() + 15
    try:
        while monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.25)
            if first and last[0] - first[0] >= 8:
                wall = last[0] - first[0]
                sim = last[1] - first[1]
                print(f'Gazebo RTF {sim / wall:.3f}  现实 {wall:.2f} 秒，仿真 {sim:.2f} 秒')
                return
        raise SystemExit('未获得连续 8 秒的 /clock，请检查仿真是否暂停以及 ROS_DOMAIN_ID。')
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
