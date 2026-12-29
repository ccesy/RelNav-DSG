#!/usr/bin/env python3
"""Record exact exposure RGB-D, masks, boxes and K to a ROS 2 bag, independent of policy."""
import argparse
import os
import time
from pathlib import Path
import rclpy
from rclpy.serialization import serialize_message
import rosbag2_py as bag
from sensor_msgs.msg import CameraInfo, Image, PointCloud

TOPICS = {
    '/perception/synced_rgb': Image,
    '/perception/synced_depth': Image,
    '/perception/dynamic_person_mask': Image,
    '/perception/person_boxes': PointCloud,
    '/go2/camera/color/camera_info': CameraInfo,
}


def record(root, seconds):
    rclpy.init()
    node = rclpy.create_node('record_follow_inputs')
    writer = bag.SequentialWriter()
    writer.open(bag.StorageOptions(uri=str(root), storage_id='sqlite3'), bag.ConverterOptions('', ''))
    pending = {}
    last = count = 0

    def add(topic, msg):
        nonlocal last, count
        ns = msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
        if ns <= last:
            return
        frame = pending.setdefault(ns, {})
        frame[topic] = msg
        if len(frame) == len(TOPICS):
            # Record messages grouped by acquisition, not transport latency.
            for key in TOPICS:
                writer.write(key, serialize_message(frame[key]), ns)
            count += 1
            last = ns
        for key in list(pending):
            if key <= last or key < ns-500000000:
                del pending[key]

    for key, cls in TOPICS.items():
        writer.create_topic(bag.TopicMetadata(name=key, type='sensor_msgs/msg/'+cls.__name__,
                                             serialization_format='cdr'))
        node.create_subscription(cls, key, lambda msg, topic=key: add(topic, msg),
                                 rclpy.qos.qos_profile_sensor_data)
    start = time.monotonic()
    while last*1.e-9 < seconds and time.monotonic()-start < seconds*3+12:
        rclpy.spin_once(node, timeout_sec=.03)
    print(root, count, last*1.e-9)
    del writer
    node.destroy_node()
    rclpy.try_shutdown()
    if count < 10:
        raise RuntimeError("Too few complete exposures")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('--until', type=float, required=True)
    args = parser.parse_args()
    if os.getenv('ROS_LOCALHOST_ONLY')!='1' or os.getenv('ROS_DOMAIN_ID')!='154':
        parser.error('Simulation only, set localhost domain 154')
    record(args.bag, args.until)
