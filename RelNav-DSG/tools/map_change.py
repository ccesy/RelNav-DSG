"""Cold-switch a running local ReLNav patrol after the controller confirms STOP."""

import argparse
import datetime as dt
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

import rclpy
from std_srvs.srv import SetBool

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/relnav_bringup/scripts"))
from patrol import load_patrol_route, scheduled_slot_for


def patrol_launch_pid(node, client, *, stop: bool) -> int:
    result = client.call_async(SetBool.Request(data=stop))
    rclpy.spin_until_future_complete(node, result)
    response = result.result()
    if not response.success:
        raise RuntimeError(response.message)
    return int(response.message)


def end_launch(node, root: Path) -> list[str]:
    client = node.create_client(SetBool, "/relnav_patrol_node/stop_for_map_change")
    client.wait_for_service()
    pid = patrol_launch_pid(node, client, stop=False)
    # A pidfd cannot signal an unrelated process if the launch PID gets recycled.
    fd = os.pidfd_open(pid)
    try:
        proc = Path("/proc") / str(pid)
        argv = (proc / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
        start = argv.index("launch")
        if Path(argv[start - 1]).name != "ros2" or argv[start + 1] != "relnav_bringup":
            raise RuntimeError("STOP responder is not a local ReLNav launch")
        launch = argv[start + 2]
        if launch not in ("relnav_go2.launch.py", "relnav_full.launch.py"):
            raise RuntimeError("Unexpected launch file")
        args = argv[start + 3:]
        parameters = dict(arg.split(":=", 1) for arg in args if ":=" in arg)
        if parameters.get("mode") != "localization" or not parameters.get("patrol_route_path"):
            raise RuntimeError("Not a localization patrol")
        if (proc / "cwd" / parameters["map_package_root"]).resolve() != root:
            raise RuntimeError("Map root does not match the running patrol")
        os.chdir(proc / "cwd")
        print("Waiting for patrol STOP and stationary odometry", flush=True)
        if patrol_launch_pid(node, client, stop=True) != pid:
            raise RuntimeError("Patrol launch changed during STOP")
        signal.pidfd_send_signal(fd, signal.SIGINT)
        select.select([fd], [], [])
        replace = {"map_version", "floor_id", "patrol_route_path", "session_id",
                   "scheduled_slot", "run_immediately"}
        return [launch] + [arg for arg in args if arg.partition(":=")[0] not in replace]
    finally:
        os.close(fd)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("switch", "rollback"))
    parser.add_argument("root", type=Path)
    parser.add_argument("version", nargs="?")
    parser.add_argument("route", type=Path)
    args = parser.parse_args()
    if (args.command == "switch") != bool(args.version):
        parser.error("map-switch ROOT VERSION ROUTE or map-rollback ROOT ROUTE")
    root = args.root.resolve()
    route = args.route.resolve()
    scheduled_slot_for(load_patrol_route(route, expected_checkpoint_count=None), dt.datetime.now(dt.timezone.utc))
    maintain = ["ros2", "run", "dsg_reasoner_bridge", "relnav_map_maintain",
                args.command, str(root)]
    if args.version:
        maintain.append(args.version)
    maintain.append(str(route))
    subprocess.run([*maintain, "--check"], check=True)
    rclpy.init(args=[])
    node = rclpy.create_node("relnav_map_change")
    try:
        launch = end_launch(node, root)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    subprocess.run(maintain, check=True)
    os.execvp("ros2", ["ros2", "launch", "relnav_bringup", *launch,
                       f"session_id:={time.time_ns()}", f"patrol_route_path:={route}"])


if __name__ == "__main__":
    main()
