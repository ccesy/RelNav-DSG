#!/usr/bin/env python3
"""Measure a generated actor course in an isolated ROS domain. No cmd_vel writer."""
import argparse
import csv
import os
from pathlib import Path
import time

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path as Plan
import rclpy
from relnav_msgs.msg import FollowTrajectory, TraversabilityGrid
from relnav_msgs.srv import BindFollowTarget
from sensor_msgs.msg import PointCloud


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=["STT", "DT", "BFT_L", "BFT_R", "EXIT"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--wait", type=float, default=12.)
    args = parser.parse_args()
    if os.getenv("ROS_LOCALHOST_ONLY") != "1" or os.getenv("ROS_DOMAIN_ID") not in {"154", "155", "156", "157", "158"}:
        parser.error("Use a dedicated local simulation domain 154–158")
    if os.getenv("IGN_PARTITION") != "follow_test_" + os.getenv("ROS_DOMAIN_ID"):
        parser.error("Set an isolated IGN_PARTITION=follow_test_<domain>")
    rclpy.init()
    node = rclpy.create_node("follow_actor_course_probe")
    client = node.create_client(BindFollowTarget, "/relnav/bind_follow_target")
    latest = {}
    counts = dict.fromkeys(("odom", "grid", "boxes", "multi", "traj", "stable", "predict",
                           "halt", "path", "cmd", "nonzero", "reverse"), 0)
    last_nonzero = 0.
    request = None
    bound = False
    start = time.monotonic()

    def seconds(msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def callback(key):
        def receive(msg):
            nonlocal last_nonzero
            latest[key] = msg
            if key != "sim":
                counts[key] += 1
            if key == "traj":
                counts[("stable", "predict", "halt")[msg.tracking_state]] += 1
            if key == "boxes" and len(msg.points) > 1:
                counts["multi"] += 1
            if key == "cmd" and (msg.linear.x or msg.linear.y or msg.angular.z):
                counts["nonzero"] += 1
                counts["reverse"] += int(msg.linear.x < 0.)
                if "sim" in latest:
                    last_nonzero = seconds(latest["sim"])
        return receive

    for topic, cls, key in [
        ("/perception/person_boxes", PointCloud, "boxes"),
        ("/relnav/follow_trajectory", FollowTrajectory, "traj"),
        ("/relnav/traversability_grid", TraversabilityGrid, "grid"),
        ("/relnav/odom_base", Odometry, "odom"),
        ("/simulation/odom", Odometry, "sim"),
        ("/relnav/local_odom_plan", Plan, "path"),
        ("/cmd_vel", Twist, "cmd"),
    ]:
        node.create_subscription(cls, topic, callback(key), rclpy.qos.qos_profile_sensor_data)
    finish = args.wait + {"STT": 43, "DT": 26, "BFT_L": 25, "BFT_R": 25, "EXIT": 22}[args.case]
    next_sample = 0.
    with args.output.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["case", "sim_s", "bound", *counts, "visible", "state", "score", "range",
                         "bearing", "last_nonzero_sim_s", "sim_x", "sim_y", "sim_z"])
        while time.monotonic() - start < 200.:
            rclpy.spin_once(node, timeout_sec=.03)
            if "sim" not in latest:
                continue
            gt = latest["sim"]
            now = seconds(gt)
            boxes = latest.get("boxes")
            # In the generated worlds only the intended actor is initially in
            # the central third. Use no simulator pose information for target ID.
            if (args.wait-3 <= now < args.wait and not request and not bound and boxes
                    and client.service_is_ready() and 0 <= now-seconds(boxes) < .20):
                central = []
                for i, p in enumerate(boxes.points):
                    w, h = (int(ch.values[i]) for ch in boxes.channels[:2])
                    if abs(p.x + .5*w - 424) < 120 and h >= 170:
                        central.append([int(p.x), int(p.y), int(p.x)+w, int(p.y)+h])
                if len(central) == 1:
                    print("binding", central[0], flush=True)
                    request = client.call_async(BindFollowTarget.Request(session_id=time.time_ns(), bbox_xyxy=central[0]))
            if request and request.done():
                bound = request.result().success
                print(request.result(), flush=True)
                request = None
            if now >= next_sample:
                next_sample = now + .10
                t = latest.get("traj")
                pose = gt.pose.pose.position
                writer.writerow([args.case, round(now, 3), int(bound), *counts.values(),
                                 len(boxes.points) if boxes else -1, t.tracking_state if t else -1,
                                 round(t.identity_confidence, 3) if t else "",
                                 round(t.est_target_range_m, 3) if t else "",
                                 round(t.est_target_bearing_rad, 3) if t else "",
                                 round(last_nonzero, 3), round(pose.x, 4), round(pose.y, 4), round(pose.z, 4)])
                output.flush()
            if now >= finish:
                break
        else:
            raise TimeoutError("Gazebo failed to reach the end of the course")
    node.destroy_node()
    rclpy.shutdown()
    if not bound or not counts["traj"]:
        raise RuntimeError("No complete bind/trajectory sequence")


if __name__ == "__main__":
    main()
