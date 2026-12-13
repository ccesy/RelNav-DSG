#!/usr/bin/env python3
"""Render a schematic isometric preview directly from the site's SDF geometry.

This uses Matplotlib's offline renderer, not Gazebo. It needs matplotlib and
numpy only for documentation generation; neither is needed to run the world.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import os
import xml.etree.ElementTree as ET

# Keep the optional renderer usable in read-only home directories.
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'indoor-preview-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from props_support import model_bounds


def pose_matrix(text):
    values = [float(v) for v in (text or '0 0 0 0 0 0').split()]
    x, y, z, roll, pitch, yaw = values
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    transform = np.eye(4)
    transform[:3, :3] = [[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                         [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                         [-sp, cp*sr, cp*cr]]
    transform[:3, 3] = [x, y, z]
    return transform


def geometry_faces(geometry):
    box = geometry.find('box')
    if box is not None:
        x, y, z = np.array([float(v) for v in box.findtext('size').split()]) / 2
        vertices = np.array([[-x,-y,-z], [x,-y,-z], [x,y,-z], [-x,y,-z],
                             [-x,-y,z], [x,-y,z], [x,y,z], [-x,y,z]])
        return [vertices[indices] for indices in ([0,3,2,1], [4,5,6,7],
                [0,1,5,4], [1,2,6,5], [2,3,7,6], [3,0,4,7])]
    cylinder = geometry.find('cylinder')
    if cylinder is not None:
        radius = float(cylinder.findtext('radius'))
        half = float(cylinder.findtext('length')) / 2
        angles = np.linspace(0, 2*np.pi, 13)[:-1]
        bottom = np.column_stack([radius*np.cos(angles), radius*np.sin(angles), np.full(12, -half)])
        top = bottom.copy()
        top[:, 2] = half
        faces = [bottom[::-1], top]
        for i in range(12):
            j = (i+1) % 12
            faces.append(np.array([bottom[i], bottom[j], top[j], top[i]]))
        return faces
    raise ValueError('Unsupported geometry in preview: ' + ET.tostring(geometry, encoding='unicode'))


def read_faces(world):
    faces, colors, floor_faces, floor_colors = [], [], [], []
    light = np.array([-0.4, -0.6, 0.85])
    light /= np.linalg.norm(light)
    for model in world.findall('model'):
        model_pose = pose_matrix(model.findtext('pose'))
        for link in model.findall('link'):
            link_pose = model_pose @ pose_matrix(link.findtext('pose'))
            for visual in link.findall('visual'):
                transform = link_pose @ pose_matrix(visual.findtext('pose'))
                rgba = np.array([float(v) for v in visual.findtext('material/diffuse', '0.7 0.7 0.7 1').split()])
                for face in geometry_faces(visual.find('geometry')):
                    vertices = (transform @ np.column_stack([face, np.ones(len(face))]).T).T[:, :3]
                    normal = np.cross(vertices[1]-vertices[0], vertices[2]-vertices[0])
                    normal /= np.linalg.norm(normal)
                    brightness = 0.66 + 0.34*max(0, np.dot(normal, light))
                    color = [*np.clip(rgba[:3]*brightness, 0, 1), rgba[3]]
                    # Large floor faces must be drawn first: average-depth
                    # painter sorting cannot resolve a room behind one giant
                    # ground polygon correctly without a true depth buffer.
                    if vertices[:, 2].max() < 0.05:
                        floor_faces.append(vertices)
                        floor_colors.append(color)
                    else:
                        faces.append(vertices)
                        colors.append(color)
    return faces, colors, floor_faces, floor_colors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = Path(__file__).resolve().parents[1]
    parser.add_argument('--world', type=Path, default=source/'worlds/indoor_site.sdf')
    parser.add_argument('--layout', type=Path, default=source/'config/layout.json')
    parser.add_argument('--output', type=Path, default=source/'docs/preview.png')
    args = parser.parse_args()
    world = ET.parse(args.world).getroot().find('world')
    layout = json.loads(args.layout.read_text())
    faces, colors, floor_faces, floor_colors = read_faces(world)
    # Imported props are bounding silhouettes in this offline schematic.
    # The separate props_gazebo.png is the actual textured rendering.
    for prop in layout.get('props', []):
        lo, hi = model_bounds(args.world.parent.parent/'models'/prop['model'])
        geo = ET.Element('geometry'); box = ET.SubElement(geo, 'box')
        ET.SubElement(box, 'size').text = ' '.join(str(b-a) for a,b in zip(lo,hi))
        offset = np.eye(4); offset[:3,3] = (np.array(lo)+np.array(hi))/2
        matrix = pose_matrix(' '.join(map(str,prop['pose']))) @ offset
        for face in geometry_faces(geo):
            faces.append((matrix @ np.column_stack([face,np.ones(len(face))]).T).T[:,:3])
            colors.append([0.96,0.45,0.13,1])

    background = '#111e28'
    fig = plt.figure(figsize=(16, 10), facecolor=background)
    ax = fig.add_axes([-0.035, 0.09, 1.07, 0.86], projection='3d', computed_zorder=False)
    ax.set_facecolor(background)
    ax.add_collection3d(Poly3DCollection(floor_faces, facecolors=floor_colors,
                         edgecolors='none', zsort='average', zorder=1))
    ax.add_collection3d(Poly3DCollection(faces, facecolors=colors,
                         edgecolors=(0.07, 0.12, 0.14, 0.30), linewidths=0.13,
                         zsort='average', zorder=2))
    ax.set(xlim=(-31, 31), ylim=(-21, 21), zlim=(-0.3, 4.0))
    ax.set_box_aspect((62, 42, 4.3))
    ax.set_proj_type('ortho')
    ax.view_init(elev=52, azim=-59)
    ax.dist = 10.2
    ax.set_axis_off()
    fig.text(0.055, 0.946, 'INDOOR RESEARCH CAMPUS', fontsize=24, weight='bold', color='#eff5f6')
    width, height = layout['size']
    rooms = len(layout['rooms'])
    doors = len(layout['doors'])
    models = len(world.findall('model')) + len(world.findall('include'))
    fig.text(0.055, 0.912, f'{width} × {height} m  /  {rooms} furnished zones  /  connected indoor circulation', fontsize=13, color='#a5c3d0')
    fig.text(0.945, 0.94, f'{width*height} m²', fontsize=25, color='#efc578', ha='right', weight='bold')
    fig.text(0.945, 0.914, 'GAZEBO FORTRESS', fontsize=10, color='#a5c3d0', ha='right')

    columns = [(.055, f'{rooms} ZONES', 'Offices · labs · meeting rooms · warehouse'),
               (.40, f'{doors} DOORWAYS', '1.8–2.4 m doors · 3–6 m circulation widths'),
               (.745, f'{models} MODELS', f'{len(layout.get("props", []))} interactive / semantic prop instances')]
    for x, title, caption in columns:
        fig.text(x, .098, title, fontsize=13, color='#f0c576', weight='bold')
        fig.text(x, .074, caption, fontsize=9, color='#a5c3d0')
    fig.text(.055, .033, 'SCHEMATIC PREVIEW  ·  Imported props shown as bounding silhouettes  ·  Not a Gazebo screenshot',
             fontsize=9, color='#718e9e')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, facecolor=background)
    plt.close(fig)
    print(f'Wrote {args.output} from {models} SDF models and {len(faces)+len(floor_faces)} faces.')


if __name__ == '__main__':
    main()
