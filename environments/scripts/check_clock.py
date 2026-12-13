#!/usr/bin/env python3
"""Detect mixed simulation clocks (one ROS bridge can relay multiple Gazebo clocks)."""
import argparse
import json
import time

import rclpy
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=5)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error('--seconds must be positive')
    rclpy.init()
    node = rclpy.create_node('indoor_clock_check')
    values = []
    subscription = node.create_subscription(
        Clock, '/clock', lambda m: values.append(m.clock.sec + m.clock.nanosec * 1e-9),
        qos_profile_sensor_data)
    try:
        end = time.monotonic() + args.seconds
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.1)
        jumps = sum(b < a for a, b in zip(values, values[1:]))
        ok = len(values) > 1 and values[-1] > values[0] and jumps == 0
        print(json.dumps({'ok': ok, 'messages': len(values), 'backward_jumps': jumps,
                          'time_range': [min(values), max(values)] if values else []}, indent=2))
        return 0 if ok else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
