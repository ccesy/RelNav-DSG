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
    # Probe only the producers that belong to the launched topology. Mapping
    # normally runs without an LLM, and odom_only has no DSG publisher.
    until = time.monotonic() + 12.
    while time.monotonic() < until:
        rclpy.spin_once(node, timeout_sec=.1)
        if "cuda_elevation_map" in node.get_node_names():
            break
    names = set(node.get_node_names())
    required = ["/perception/synced_rgb", "/perception/synced_depth",
                "/relnav/odom_base", "/relnav/traversability_grid"]
    if "hydra" in names:
        required += ["/semantic/label_image", "/relnav/online/static_depth"]
    if "trt_seg_node" in names:
        required.append("/perception/dynamic_person_mask")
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
    ok = all(counts.get(k) for k in required) and (
        "trt_seg_node" not in names or "TensorRT" in usage)
    if "reasoner_bridge_node" not in names:
        return 0 if ok else 1
    try:
        direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with direct.open("http://127.0.0.1:8080/health", timeout=4) as response:
            healthy = json.load(response).get("status") == "ok"
    except (OSError, ValueError):
        healthy = False
    print("llama-server health", "OK" if healthy else "not ready")
    return 0 if ok and healthy else 1


if __name__ == "__main__":
    raise SystemExit(main())
