#!/usr/bin/env python3
"""Generate the self-contained two-floor relnav_campus Fortress fixture."""
import argparse
import re
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import cv2


def nums(values):
    return " ".join(f"{n:.6g}" for n in values)


def scene():
    sdf = ET.fromstring("""<sdf version="1.9"><world name="relnav_campus">
      <gravity>0 0 -9.81</gravity>
      <physics name="fortress" type="ignored">
        <max_step_size>0.002</max_step_size><real_time_factor>1.0</real_time_factor>
      </physics>
      <plugin filename="ignition-gazebo-physics-system" name="ignition::gazebo::systems::Physics"/>
      <plugin filename="ignition-gazebo-user-commands-system" name="ignition::gazebo::systems::UserCommands"/>
      <plugin filename="ignition-gazebo-scene-broadcaster-system" name="ignition::gazebo::systems::SceneBroadcaster"/>
      <plugin filename="ignition-gazebo-sensors-system" name="ignition::gazebo::systems::Sensors">
        <render_engine>ogre2</render_engine>
      </plugin>
      <plugin filename="ignition-gazebo-imu-system" name="ignition::gazebo::systems::Imu"/>
      <scene><ambient>0.65 0.65 0.65 1</ambient><background>0.5 0.62 0.72 1</background><shadows>true</shadows></scene>
      <light name="sun" type="directional"><pose>30 0 25 0 0 0</pose>
        <diffuse>0.9 0.9 0.88 1</diffuse><direction>-0.8 -0.2 -1</direction>
        <cast_shadows>true</cast_shadows></light>
    </world></sdf>""")
    world = sdf[0]
    concrete = (.66, .71, .72)
    floor = (.43, .49, .52)
    navy = (.05, .18, .27)
    ochre = (.84, .40, .12)
    ivory = (.94, .94, .93)

    def box(name, lo, hi, color=concrete, solid=True):
        assert all(v > u for u, v in zip(lo, hi))
        model = ET.SubElement(world, "model", name=name)
        ET.SubElement(model, "static").text = "true"
        ET.SubElement(model, "pose").text = nums([(u+v)/2 for u, v in zip(lo, hi)])+" 0 0 0"
        link = ET.SubElement(model, "link", name="body")
        for kind in (["visual", "collision"] if solid else ["visual"]):
            part = ET.SubElement(link, kind, name=kind)
            shape = ET.SubElement(ET.SubElement(part, "geometry"), "box")
            ET.SubElement(shape, "size").text = nums([v-u for u, v in zip(lo, hi)])
            if kind == "visual":
                material = ET.SubElement(part, "material")
                for term in ("diffuse", "ambient"):
                    ET.SubElement(material, term).text = nums(color)+" 1"

    def station(tag, h):
        # Black border spans exactly 16 cm. Facing -X, increasing image
        # columns point along +Y. The white backing supplies the quiet zone.
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        bits = cv2.aruco.drawMarker(dictionary, tag, 8)
        box(f"station_{tag}", (-11.99, -.16, h+.16), (-11.96, .16, h+.48), ivory)
        for row in range(8):
            for col in range(8):
                if bits[row, col]:
                    continue
                y, z = (col-4)*.02, h+.32+(3-row)*.02
                box(f"tag_{tag}_{row}_{col}", (-11.9601, y, z),
                    (-11.959, y+.02, z+.02), (.004, .004, .004), False)

    box("floor_1", (-12, -8, -.16), (12, 8, 0), floor)
    # The upper slab is split around both the stairwell and unguarded atrium.
    # No hidden collision slab or mesh extends through either opening.
    for i, (x0, x1, y0, y1) in enumerate([
            (-12, 12, -8, -6.5), (-12, 2, -6.5, -2.5), (7, 12, -6.5, -2.5),
            (-12, 12, -2.5, 3), (-12, 0, 3, 6.6), (4.7, 12, 3, 6.6),
            (-12, 12, 6.6, 8)]):
        box(f"floor_2_slab_{i}", (x0, y0, 2.84), (x1, y1, 3), floor)
    box("roof", (-12, -8, 5.84), (12, 8, 6))
    for level, tag in enumerate((101, 201)):
        h = level * 3
        prefix = f"F{level+1}_"
        box(prefix+"west", (-12.15, -8, h), (-12, 8, h+3))
        station(tag, h)
        for side in (-1, 1):
            ya, yb = sorted((side*8, side*8.15))
            box(prefix+f"facade_{side}", (-12, ya, h), (12, yb, h+3))
            ya, yb = sorted((side*1.6, side*1.72))
            # Exits to the stair hall and atrium at x=-2 and x=8.5.
            for index, (xa, xb) in enumerate([(-12, -3.2), (-.8, 7.4), (9.6, 12)]):
                box(prefix+f"inner_{side}_{index}", (xa, ya, h), (xb, yb, h+2.84), ivory)
            for i, x in enumerate((-11, -9, -6, -4, 0, 2, 4, 6, 10)):
                # Repeat the same texture on both levels to exercise ambiguity.
                y = 1.59*side
                box(prefix+f"trim_{side}_{i}", (x, y-.01, h), (x+.18, y+.01, h+1.6),
                    navy if i % 2 else ochre)
        for j in range(11):
            x = -11 + j*2
            box(prefix+f"floor_mark_{j}", (x, -.75, h+.0001),
                (x+.055, .75, h+.001), navy, False)
        for j, (ya, yb) in enumerate([(-8, -1.6), (1.6, 8)] if not level else [(-8, 8)]):
            box(prefix+f"east_{j}", (12, ya, h), (12.15, yb, h+3))

    # Two opposed 10-riser flights with real 28 cm treads, 1.5 m mid-landing.
    for k in range(10):
        box(f"flight_A_{k+1}", (.28*k, 3, 0), (.28*(k+1), 4.8, .15*(k+1)),
            floor if k % 2 else concrete)
        box(f"flight_B_{k+1}", (2.8-.28*(k+1), 4.8, 0), (2.8-.28*k, 6.6, 1.5+.15*(k+1)),
            floor if k % 2 else concrete)
    box("landing", (2.8, 3, 0), (4.7, 6.6, 1.5), concrete)
    box("spine", (0, 4.76, 0), (2.8, 4.84, 3.75), navy)

    # Tile boundaries are geometric seams, never step discontinuities.
    for i in range(2):
        for j in range(2):
            x, y = 12+40*i, -40+40*j
            box(f"outdoor_{i}_{j}", (x, y, -.12), (x+40, y+40, 0),
                (.50+.05*i, .53+.04*j, .47))
    for i in range(8):
        for side in (-1, 1):
            x, y = 16+10*i, side*(3+i%3)
            box(f"planter_{i}_{side}", (x, y-1, 0), (x+1, y+1, .52), ochre)
            box(f"post_{i}_{side}", (x+.38, y-.12, .52), (x+.62, y+.12, 2+i%4*.5), navy)
    return sdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    sdf = scene()
    ET.indent(sdf, space="  ")
    # Keep each simple box on one line. The Python source is authoritative.
    content = ET.tostring(sdf, encoding="unicode")
    content = re.sub(r"<model .*?</model>", lambda m: re.sub(r">\s+<", "><", m.group()), content, flags=re.S)
    if args.check:
        if content+"\n" != args.path.read_text():
            raise ValueError("Re-generate relnav_campus.sdf after editing its geometry")
        subprocess.run(["ign", "sdf", "-k", args.path], check=True)
    else:
        args.path.write_text(content+"\n")


if __name__ == "__main__":
    main()
