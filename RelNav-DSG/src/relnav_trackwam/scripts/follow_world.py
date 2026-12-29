#!/usr/bin/env python3
"""Generate reproducible Gazebo Fortress actor courses, with no ROS velocity source."""
import argparse
from pathlib import Path
import random
import math
import xml.etree.ElementTree as ET

node = ET.SubElement


def box(world, name, center, size, rgb, solid=True):
    model = node(world, "model", name=name)
    node(model, "static").text = "true"
    node(model, "pose").text = " ".join(map(str, (*center, 0, 0, 0)))
    link = node(model, "link", name="body")
    for kind in (("visual", "collision") if solid else ("visual",)):
        part = node(link, kind, name=kind)
        node(node(node(part, "geometry"), "box"), "size").text = " ".join(map(str, size))
        if kind == "visual":
            material = node(part, "material")
            for lighting in ("ambient", "diffuse"):
                node(material, lighting).text = rgb + " 1"


def actor(world, name, mesh, waypoints, wait):
    subject = node(world, "actor", name=name)
    node(node(subject, "skin"), "filename").text = mesh
    animation = node(subject, "animation", name="walk")
    node(animation, "filename").text = mesh
    node(animation, "interpolate_x").text = "true"
    script = node(subject, "script")
    # Fortress 6.18 stalls at the first RGB-D frame for non-looping actors.
    # Keep them off-course for 120 s after the run before a possible replay.
    node(script, "loop").text = "true"
    node(script, "auto_start").text = "true"
    path = node(script, "trajectory", id="0", type="walk")
    # Small displacements keep the animation's path length strictly increasing.
    _, x, y, z, yaw = waypoints[0]
    points = [(0, x, y, z, yaw), (wait, x + .05*math.cos(yaw), y + .05*math.sin(yaw), z, yaw)]
    for t, x, y, z, yaw in waypoints[1:]:
        points.append((t+wait, x, y, z, yaw))
    points.append((points[-1][0]+120, x+.05*math.cos(yaw), y+.05*math.sin(yaw), z, yaw))
    for t, x, y, z, yaw in points:
        waypoint = node(path, "waypoint")
        node(waypoint, "time").text = str(t)
        node(waypoint, "pose").text = f"{x} {y} {1+z} 0 0 {yaw}"


def generate(case, mesh, wait):
    root = ET.Element("sdf", version="1.9")
    world = node(root, "world", name="indoor_site")
    physics = node(world, "physics", name="follow_test", type="ignored")
    node(physics, "max_step_size").text = "0.002"
    for name, filename in (("Physics", "physics"), ("UserCommands", "user-commands"),
                           ("SceneBroadcaster", "scene-broadcaster"), ("Sensors", "sensors"),
                           ("Imu", "imu")):
        plugin = node(world, "plugin", filename=f"ignition-gazebo-{filename}-system",
                      name=f"ignition::gazebo::systems::{name}")
        if name == "Sensors":
            node(plugin, "render_engine").text = "ogre2"
    sun = node(world, "light", type="directional", name="sun")
    node(sun, "direction").text = "-0.2 0.5 -1"
    node(sun, "diffuse").text = "0.8 0.8 0.8 1"
    node(node(world, "scene"), "ambient").text = "0.7 0.7 0.7 1"
    box(world, "floor", (5, 0, -.05), (20, 14, .1), ".60 .55 .52")
    # Repeatable, nonperiodic visual landmarks for the stereo front end.
    rng = random.Random(218)
    for i in range(250):
        shade = rng.uniform(.08, .4)
        box(world, f"mark_{i}", (rng.uniform(-1, 12), rng.uniform(-4, 4), .0005),
            (rng.uniform(.06, .25), rng.uniform(.07, .20), .001),
            f"{shade} {shade} {shade}", False)
    path = [(0, 2, 0, 0, 0), (5, 3.5, 0, 0, 0)]
    if case == "STT":
        # Eight 15 cm risers with 28 cm treads and a matching descent.
        for i in range(8):
            h = .15*(i+1)
            for j, x in enumerate((4.14+.28*i, 10.06-.28*i)):
                box(world, f"step_{j}_{i}", (x, 0, h/2), (.28, 2.4, h), ".45 .41 .30")
        box(world, "landing", (7.1, 0, .60), (1.72, 2.4, 1.2), ".41 .42 .33")
        path.extend([(7, 4, 0, 0, 0), (16, 6.24, 0, 1.2, 0), (22, 7.96, 0, 1.2, 0),
                     (31, 10.2, 0, 0, 0), (34, 11, 0, 0, 1.57), (42, 11, 2.4, 0, 1.57)])
    elif case == "DT":
        path.append((25, 9.5, 0, 0, 0))
        for i in range(3):
            y = 3.5 if i % 2 else -3.5
            x, t = 4.15+1.65*i, 7+5.5*i
            heading = -1.57 if y > 0 else 1.57
            actor(world, f"distractor_{i}", mesh,
                  [(0, x, y, 0, heading), (t-5, x, y, 0, heading),
                   (t+5, x, -y, 0, heading)], wait)
    elif case.startswith("BFT"):
        side = 1 if case == "BFT_L" else -1
        box(world, "pillar", (4.25, 0, 1.2), (.36, .5, 2.4), ".33 .34 .36")
        # Left and right variants share exactly the same approach.
        path.extend([(8, 4, .72, 0, .4), (11, 4.9, .3, 0, -.7),
                     (12, 5.2, 0, 0, 0), (16, 5.8, side, 0, side*1.2),
                     (24, 6.5, 3*side, 0, side*1.2)])
    else:
        for i, y in enumerate((-2., 2.)):
            box(world, f"wall_{i}", (5, y, 1.25), (.2, 2.9, 2.5), ".4 .48 .5")
        path.extend([(12, 5.6, 0, 0, 1.57), (16, 5.9, 1.5, 0, 1.57),
                     (30, 5.9, 5, 0, 1.57)])
    actor(world, "bound_person", mesh, path, wait)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("STT", "DT", "BFT_L", "BFT_R", "EXIT"))
    parser.add_argument("--mesh", type=Path, required=True, help="Gazebo actor walk.dae")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait", type=float, default=30., help="Initial hold in simulation seconds")
    args = parser.parse_args()
    if args.wait <= 0:
        parser.error("--wait must be positive")
    sdf = generate(args.case, str(args.mesh.resolve(strict=True)), args.wait)
    ET.indent(sdf)
    ET.ElementTree(sdf).write(args.output, encoding="utf-8", xml_declaration=True)
