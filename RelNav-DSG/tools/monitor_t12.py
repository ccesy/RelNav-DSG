#!/usr/bin/env python3
"""Read-only T12 telemetry collector for a running ReLNav deployment.

Use one output directory per workload. The raw timing data are append-only.
No controller, task, TF publisher, or fault injection is created here.
"""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import time

import numpy as np
import psutil
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from relnav_msgs.msg import ExecutionStatus, FollowTrajectory, TraversabilityGrid
from rclpy.qos import qos_profile_sensor_data


# Linux comm may truncate a process to 15 bytes or report only python3.
# Use executable/script basenames so launch parents and command-line string
# arguments do not get counted a second time. Never persist the command line.
STACK_BINARIES = frozenset({
    'component_container_mt', 'component_container', 'controller_server',
    'behavior_server', 'lifecycle_manager', 'relnav_pgo_node', 'cuda_elevation_node',
    'rgbd_sync_relay_node', 'hydra_ros_node', 'llama-server', 'run_subscribe_msckf',
    'robot_state_publisher', 'cpu_seg', 'trackwam_follow_node', 'nav2_goal_bridge_node',
    'topo_planner_node', 'reasoner_bridge_node',
})
STACK_SCRIPTS = frozenset({'cuvslam_odom.py', 'patrol.py', 'click_goal.py', 'follow_scan_web.py'})


def stack_process(name, cmdline):
    if not cmdline:
        return bool(name) and any(name in (exe, exe[:15]) for exe in STACK_BINARIES | STACK_SCRIPTS)
    executable = os.path.basename(cmdline[0])
    if executable in STACK_BINARIES or executable in STACK_SCRIPTS:
        return True
    if executable.startswith('python'):
        args = iter(cmdline[1:])
        for arg in args:
            if arg in ('-c', '-m'):
                return False
            if arg in ('-X', '-W'):
                next(args, None)
            elif not arg.startswith('-'):
                return os.path.basename(arg) in STACK_SCRIPTS
    return False


def stack_rss():
    for process in psutil.process_iter(['name', 'cmdline', 'memory_info']):
        try:
            info = process.info
            memory = info.get('memory_info')
            if memory is not None and stack_process(info.get('name'), info.get('cmdline')):
                yield memory.rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            # A process can exit between the snapshot and this sample.
            continue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seconds', type=float, default=14400.)
    parser.add_argument('--workload', required=True, choices=['localization', 'mapping', 'follow', 'reasoner'])
    parser.add_argument('--sim', action='store_true')
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error('seconds must be finite and positive')
    args.output.mkdir(parents=True, exist_ok=False)
    rclpy.init(args=[])
    node = rclpy.create_node('relnav_telemetry', cli_args=['--ros-args', '-p',
                            'use_sim_time:='+str(args.sim).lower()])
    device = Path('/proc/device-tree/model')
    model = device.read_bytes().strip(b'\0').decode() if device.exists() else platform.machine()
    metadata = dict(platform=model, workload=args.workload, requested_s=args.seconds,
                    simulated_clock=args.sim, ros_domain_id=os.getenv('ROS_DOMAIN_ID', '0'))
    (args.output/'platform.json').write_text(json.dumps(metadata, indent=2))
    start = time.monotonic()
    counts = Counter()
    previous = {}
    last_grid = None
    samples = args.output/'timings.csv'
    with samples.open('x') as out, (args.output/'resource.csv').open('x') as usage, \
            (args.output/'tegrastats.txt').open('x') as board:
        writer = csv.writer(out)
        writer.writerow(['elapsed_s', 'stream', 'period_ms', 'age_ms', 'state'])
        resources = csv.writer(usage)
        resources.writerow(['elapsed_s', 'cpu_pct', 'system_used_MiB', 'stack_rss_sum_MiB', 'processes'])
        # Jetson reports shared memory, GR3D clock, rails and temperatures in
        # tegrastats. Never label workstation numbers as board measurements.
        stats = subprocess.Popen(['tegrastats', '--interval', '1000'], stdout=board,
                                 stderr=subprocess.STDOUT) if shutil.which('tegrastats') else None

        def observe(name, message):
            nonlocal last_grid
            now = node.get_clock().now().nanoseconds
            t = time.monotonic() - start
            if name == 'cmd':
                # Twist has no stamp. Age of the last received grid is an
                # upper-level proxy only, not a sensor-to-actuator latency.
                stamp = last_grid
            else:
                stamp = rclpy.time.Time.from_msg(message.header.stamp).nanoseconds
            if name == 'grid':
                last_grid = stamp
            state = getattr(message, 'tracking_state', getattr(message, 'status', ''))
            writer.writerow([round(t, 6), name,
                             round((now-previous[name])*1e-6, 4) if name in previous else '',
                             round((now-stamp)*1e-6, 4) if stamp and now>=stamp else '', state])
            previous[name] = now
            counts[name] += 1

        for name, topic, cls in [('odom', '/relnav/odom_base', Odometry),
                                 ('grid', '/relnav/traversability_grid', TraversabilityGrid),
                                 ('follow', '/relnav/follow_trajectory', FollowTrajectory),
                                 ('status', '/relnav/execution_status', ExecutionStatus),
                                 ('cmd', '/cmd_vel', Twist)]:
            node.create_subscription(cls, topic, lambda m, k=name: observe(k, m), qos_profile_sensor_data)
        next_sample = start
        try:
            while rclpy.ok() and time.monotonic() - start < args.seconds:
                rclpy.spin_once(node, timeout_sec=.1)
                if time.monotonic() < next_sample:
                    continue
                next_sample = time.monotonic() + 1
                rss = list(stack_rss())
                resources.writerow([round(time.monotonic()-start, 4), psutil.cpu_percent(),
                                    psutil.virtual_memory().used/2**20, sum(rss)/2**20, len(rss)])
                out.flush()
                usage.flush()
        except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
            pass
        finally:
            metadata.update(elapsed_s=time.monotonic()-start, messages=dict(counts),
                            board_telemetry=bool(stats and stats.poll() is None))
            if stats and stats.poll() is None:
                stats.send_signal(signal.SIGINT)
                try:
                    stats.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    stats.terminate()
                    stats.wait(timeout=3)
            node.destroy_node()
            rclpy.try_shutdown()
    summary = {}
    # Re-read per stream to keep resident memory bounded during acquisition.
    for name in counts:
        with samples.open() as stream:
            timings = np.array([[float(r[k] or 'nan') for k in ('period_ms','age_ms')]
                                for r in csv.DictReader(stream) if r['stream']==name])
        summary[name] = {}
        for j, field in enumerate(('period_ms','age_ms')):
            valid = timings[np.isfinite(timings[:,j]), j]
            if valid.size:
                summary[name][field] = np.percentile(valid,[50,95,99]).tolist()
    metadata['percentiles_50_95_99'] = summary
    (args.output/'summary.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(json.dumps(metadata))


if __name__ == '__main__':
    main()
