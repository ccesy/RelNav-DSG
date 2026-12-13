"""Observe a running Go2 stack without publishing any motion or navigation requests."""
import json
import subprocess
import time
import urllib.request
from pathlib import Path

import rclpy
from rclpy.qos import qos_profile_sensor_data
from rosidl_runtime_py.utilities import get_message

def gpu_processes():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        text=True)
    usage = {}
    for line in output.splitlines():
        if "," not in line:
            continue
        pid, memory = map(str.strip, line.split(",", 1))
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
        except (FileNotFoundError, PermissionError):
            continue
        if b"relnav_perception_container" in cmd:
            usage["TensorRT"] = (pid, memory)
        if b"llama-server" in cmd and b"--port 8080 " in cmd:
            usage["llama-server"] = (pid, memory)
    return usage


def main():
    rclpy.init()
    node = rclpy.create_node("relnav_gpu_check")
    required = ("/semantic/label_image", "/ov_msckf/odom_base", "/hydra/backend/dsg")
    counts = {}
    try:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline and not all(counts.get(k) for k in required):
            for topic, types in node.get_topic_names_and_types():
                if topic in required and topic not in counts:
                    counts[topic] = 0
                    def observe(msg, key=topic):
                        counts[key] += 1
                    node.create_subscription(get_message(types[0]), topic, observe, qos_profile_sensor_data)
            for _ in range(60):
                rclpy.spin_once(node, timeout_sec=0.02)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    usage = gpu_processes()
    for key in ("TensorRT", "llama-server"):
        pid, memory = usage.get(key, ("missing", "-"))
        print(f"{key}  PID {pid}  {memory} MiB")
    for topic in required:
        print(topic, counts.get(topic, "no publisher"))
    try:
        direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with direct.open("http://127.0.0.1:8080/health", timeout=4) as response:
            healthy = json.load(response).get("status") == "ok"
    except (OSError, ValueError):
        healthy = False
    print("llama-server health", "OK" if healthy else "not ready")
    return 0 if len(usage) == 2 and healthy and all(counts.get(k) for k in required) else 1


if __name__ == "__main__":
    raise SystemExit(main())
