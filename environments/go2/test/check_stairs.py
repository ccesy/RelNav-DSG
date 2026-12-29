#!/usr/bin/env python3
"""Run an isolated Fortress physics test using the installed Go2 policy."""
import argparse
import os
from pathlib import Path
import shlex
import signal
import subprocess
import tempfile
import uuid
import xml.etree.ElementTree as ET


def world_with_stairs(model, rise, descending=False):
    # Deliberately omit rendering. All collisions, inertia, PD and policy
    # updates remain active, with no fixed base or hidden supporting ramp.
    sdf = ET.fromstring("""<sdf version="1.9"><world name="r5stairs">
      <gravity>0 0 -9.81</gravity>
      <physics name="indoor_physics" type="ignored">
        <max_step_size>0.002</max_step_size><real_time_factor>3.0</real_time_factor>
      </physics>
      <plugin filename="ignition-gazebo-physics-system" name="ignition::gazebo::systems::Physics"/>
    </world></sdf>""")
    world = sdf[0]
    start_z = 18*rise if descending else 0
    ET.SubElement(model, "pose").text = f"0 0 {0.369+start_z} 0 0 0"
    world.append(model)

    def box(name, x, z, length, height):
        world.append(ET.fromstring(f"""<model name="{name}"><static>true</static>
          <pose>{x} 0 {z} 0 0 0</pose><link name="base"><collision name="collision">
          <geometry><box><size>{length} 4 {height}</size></box></geometry>
          </collision></link></model>"""))

    box("floor", 3, -0.05, 22, 0.1)
    if rise:
        # Mirror the entire profile for descent. Keep +X as the direction
        # of travel and a full metre of flat approach before the first drop.
        if descending:
            box("upper_landing", -1, 9*rise, 4, 18*rise)
        for i in range(17 if descending else 18):
            height = rise * (17-i if descending else i+1)
            box(f"step{i}", 1+(i+0.5)*0.28, height/2, 0.28, height)
        if not descending:
            box("landing", 9.04, 9*rise, 6, 18*rise)
    return ET.ElementTree(sdf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--down", action="store_true", help="Descend from the upper landing")
    parser.add_argument("--rise", type=float, default=0.17)
    parser.add_argument("--speed", type=float, default=0.65)
    parser.add_argument("--duration", type=float, default=15)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if not (0 <= args.rise <= 0.30 and 0 < args.speed <= 2 and 2 <= args.duration <= 60):
        parser.error("Expected rise 0–0.30 m, speed (0,2] m/s and duration 2–60 s.")
    here = Path(__file__).resolve().parent
    # Use a process-local transport partition for both the simulator and probe.
    env = dict(os.environ, IGN_PARTITION="stair_" + uuid.uuid4().hex, IGN_IP="127.0.0.1")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        probe = root/"probe"
        flags = subprocess.check_output(["pkg-config", "--libs", "--cflags",
                                         "ignition-transport11"], text=True)
        subprocess.run(["g++", "-std=c++17", "-O2", here/"stair_probe.cpp",
                        "-o", probe, *shlex.split(flags)], check=True)
        robot = root/"go2.urdf"
        command = ["xacro", here.parent/"urdf/go2.urdf.xacro",
                   "locomotion:=true", "joint_damping:=0.0"]
        if args.policy:
            command.append(f"velocity_policy:={args.policy.resolve(strict=True)}")
        robot.write_bytes(subprocess.check_output(command))
        model = ET.fromstring(subprocess.check_output(["ign", "sdf", "-p", robot]))[0]
        world = root/"stairs.sdf"
        world_with_stairs(model, args.rise, args.down).write(world)
        with subprocess.Popen(["ign", "gazebo", "-s", "-r", "-v", "2", world],
                              env=env, start_new_session=True) as sim:
            try:
                data = subprocess.check_output([probe, str(args.speed), str(args.duration)],
                                               text=True, timeout=2*args.duration+15, env=env)
            finally:
                if sim.poll() is None:
                    os.killpg(sim.pid, signal.SIGINT)
                try:
                    sim.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(sim.pid, signal.SIGKILL)
    if args.trace:
        args.trace.write_text(data)
    samples = [list(map(float, line.split())) for line in data.splitlines()]
    t, x, y, z, qx, qy, *_ = samples[-1]
    print(f"t={t:.3f} x={x:.3f} y={y:.3f} z={z:.3f} m")
    # 6.04 m is the upper landing. A single step is insufficient.
    # Reject any roll-over, departure from the flight or fall to the
    # floor underneath it, even if the robot happens to end upright.
    target_z = 0 if args.down else 18*args.rise
    failed = any(abs(row[2]) >= 1.8 or row[4]**2 + row[5]**2 >= .25 or row[3] < .10
                 for row in samples)
    success = (x > (6.04 if args.rise else 1.0) and not failed and
               .18 < z-target_z < .48 and qx*qx + qy*qy < 0.1)
    print(f"direction={'down' if args.down else 'up'} rise={args.rise:.2f} "
          f"furthest={max(row[1] for row in samples):.3f} "
          f"unsafe={failed} pass={success}")
    raise SystemExit(0 if success else 1)


if __name__ == "__main__":
    main()
