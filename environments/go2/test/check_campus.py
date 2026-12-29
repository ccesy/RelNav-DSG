#!/usr/bin/env python3
"""Stationary campus smoke test of RGB-D, stereo odometry and elevation.

Source the freshly built simulation and ReLNav overlays before running.
Launch isolated, no-motion simulations and inspect the final 30 samples.
"""
import argparse
import collections
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from relnav_msgs.msg import TerrainStatus, TraversabilityGrid
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

# Spawn z is foot clearance plus floor elevation, not base-link Z.
CASES = {
    "up": (-1., 3.9, .05, 0., TerrainStatus.TERRAIN_STAIR_UP),
    "down": (-.72, 5.7, 3.05, 0., TerrainStatus.TERRAIN_STAIR_DOWN),
    "atrium": (1.2, -4., 3.05, 0., TerrainStatus.TERRAIN_CLIFF_HAZARD),
    "outdoor": (15., 3., .05, 0., TerrainStatus.TERRAIN_FLAT),
    "F1": (-10.7, 0., .05, np.pi, 101),
    "F2": (-10.7, 0., 3.05, np.pi, 201),
}


def sample(name, domain, output):
    x, y, z, yaw, expected = CASES[name]
    os.environ.update(ROS_LOCALHOST_ONLY="1", ROS_DOMAIN_ID=str(domain),
                      IGN_PARTITION="campus_" + uuid.uuid4().hex)
    rclpy.init()
    node = rclpy.create_node("campus_probe")
    counts = collections.Counter()
    readings = collections.deque(maxlen=30)
    grid = collections.deque(maxlen=30)
    tags = set()
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)

    def receive(kind, msg):
        counts[kind] += 1
        if kind == "grid":
            grid.append((msg.valid_forward_range_m, msg.emergency_stop_cliff))
        elif kind == "terrain":
            readings.append(msg.terrain_mode)
        elif kind == "rgb" and counts["rgb"] % 10 == 1:
            rgb = np.frombuffer(msg.data, np.uint8).reshape((msg.height, msg.width, 3))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if msg.encoding == "rgb8" else rgb
            cv2.imwrite(str(output / (name+".png")), bgr)
            _, ids, _ = cv2.aruco.detectMarkers(bgr, dictionary)
            if ids is not None:
                tags.update(map(int, ids.ravel()))

    for topic, cls, kind in [
            ("/relnav/odom_base", Odometry, "odom"),
            ("/perception/synced_rgb", Image, "rgb"),
            ("/perception/synced_depth", Image, "depth"),
            ("/relnav/traversability_grid", TraversabilityGrid, "grid"),
            ("/relnav/terrain_status", TerrainStatus, "terrain")]:
        node.create_subscription(cls, topic, lambda m, k=kind: receive(k, m), qos_profile_sensor_data)

    # No Gazebo odometry enters the estimator. Launch in manual odom mode
    # so the test cannot send a velocity command or modify an atlas.
    cmd = ["ros2", "launch", "relnav_bringup", "relnav_go2.launch.py",
           "world_profile:=campus", "gui:=false", "mode:=odom_only", "task_mode:=manual",
           "use_taskset:=false", f"x:={x}", f"y:={y}", f"z:={z}", f"yaw:={yaw}"]
    with (output / (name+".log")).open("w") as log:
        proc = subprocess.Popen(cmd, start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
        try:
            end = time.monotonic() + 40.
            while proc.poll() is None and time.monotonic() < end and counts["grid"] < 70:
                rclpy.spin_once(node, timeout_sec=.12)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            node.destroy_node()
            rclpy.shutdown()
    complete = min(counts[k] for k in ("odom", "rgb", "depth", "grid", "terrain")) >= 30
    emergency = sum(m[1] for m in grid)
    median = float(np.median([m[0] for m in grid])) if grid else 0.
    if name.startswith("F"):
        ok = tags == {expected}
    elif name == "atrium":
        ok = emergency >= 27 and readings.count(expected) >= 27
    else:
        ok = emergency == 0 and readings.count(expected) >= 24 and median >= .85
    return dict(case=name, samples=dict(counts), tag_ids=sorted(tags),
                terrain_histogram=dict(collections.Counter(readings)),
                emergency_count=emergency, median_range_m=round(median, 3),
                passed=bool(ok and complete))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--domain", type=int, default=143)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for i, name in enumerate(args.case or CASES):
        result = sample(name, args.domain+i, args.output)
        results.append(result)
        print(json.dumps(result), flush=True)
        (args.output/"summary.json").write_text(json.dumps(results, indent=2)+"\n")
    raise SystemExit(0 if all(r["passed"] for r in results) else 1)


if __name__ == "__main__":
    main()
