#!/usr/bin/env python3
"""Offline checks: SDF/URDF, ROS bridge contracts, 3D sensing and room reachability."""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import sys
import os

import yaml


def run(*command):
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        raise AssertionError(f'{" ".join(map(str, command))}:\n{result.stdout}\n{result.stderr}')
    return result.stdout


def connectivity(layout, clearance=0.46, resolution=0.1):
    """Conservative disk footprint check on an occupancy grid (including furniture)."""
    width, height = layout['size']
    nx, ny = round(width / resolution) + 1, round(height / resolution) + 1
    blocked = bytearray(nx * ny)
    inflate = clearance + resolution / math.sqrt(2)
    obstacles = layout.get('obstacles', layout.get('collision_bounds', []))
    assert obstacles, 'layout must contain collision geometry for connectivity checking'
    for obstacle in obstacles:
        # Include everything intersecting the robot's swept height, including desks.
        if obstacle['z_min'] > 0.80 or obstacle['z_max'] < 0.05:
            continue
        x0, y0, x1, y1 = obstacle['bounds']
        a = max(0, math.ceil((x0 - inflate + width / 2) / resolution))
        b = min(nx - 1, math.floor((x1 + inflate + width / 2) / resolution))
        c = max(0, math.ceil((y0 - inflate + height / 2) / resolution))
        d = min(ny - 1, math.floor((y1 + inflate + height / 2) / resolution))
        for y in range(c, d + 1):
            blocked[y * nx + a:y * nx + b + 1] = b'\1' * max(0, b - a + 1)

    def index(x, y):
        ix, iy = round((x + width / 2) / resolution), round((y + height / 2) / resolution)
        assert 0 <= ix < nx and 0 <= iy < ny, 'waypoint outside world bounds'
        return iy * nx + ix

    spawn = index(layout['spawn']['x'], layout['spawn']['y'])
    assert not blocked[spawn], 'spawn collides with inflated obstacles'
    visited = bytearray(nx * ny)
    visited[spawn] = 1
    queue = deque([spawn])
    while queue:
        current = queue.popleft()
        x, y = current % nx, current // nx
        neighbors = []
        if x > 0:
            neighbors.append(current - 1)
        if x + 1 < nx:
            neighbors.append(current + 1)
        if y > 0:
            neighbors.append(current - nx)
        if y + 1 < ny:
            neighbors.append(current + nx)
        for nxt in neighbors:
            if not blocked[nxt] and not visited[nxt]:
                visited[nxt] = 1
                queue.append(nxt)
    unreachable = [room['label'] for room in layout['rooms']
                   if not visited[index(*room['waypoint'])]]
    assert not unreachable, 'room waypoints unreachable with 0.46m radius: ' + ', '.join(unreachable)
    return {'reachable_rooms': len(layout['rooms']), 'footprint_radius_m': clearance,
            'grid_resolution_m': resolution, 'reachable_grid_cells': sum(visited)}


def verify_collision_metadata(world, layout, site):
    """Ensure reachability is checked against actual SDF geometry, not stale metadata."""
    actual = {}
    for model in world.findall('model'):
        pose = [float(value) for value in model.findtext('pose', '0 0 0 0 0 0').split()]
        assert all(abs(value) < 1e-9 for value in pose[3:]), 'rotated collision metadata unsupported'
        for link in model.findall('link'):
            assert link.find('pose') is None, 'link-local poses need metadata transform support'
            for collision in link.findall('collision'):
                assert collision.find('pose') is None, 'collision-local poses need transform support'
                geometry = collision.find('geometry')
                if geometry.find('box') is not None:
                    sx, sy, sz = map(float, geometry.findtext('box/size').split())
                elif geometry.find('cylinder') is not None:
                    sx = sy = 2 * float(geometry.findtext('cylinder/radius'))
                    sz = float(geometry.findtext('cylinder/length'))
                else:
                    raise AssertionError('unsupported world collision geometry')
                x, y, z = pose[:3]
                if z + sz / 2 > 0.06:
                    actual[model.get('name')] = [x-sx/2, y-sy/2, x+sx/2, y+sy/2, z-sz/2, z+sz/2]
    sys.path.insert(0, str(site / 'scripts'))
    from props_support import placed_bounds
    for include in world.findall('include'):
        uri = include.findtext('uri')
        assert uri.startswith('../models/') and uri.endswith('/model.sdf'), uri
        model_path = (site / 'worlds' / uri).resolve()
        assert model_path.is_relative_to((site / 'models').resolve()) and model_path.is_file()
        bbox = placed_bounds(model_path.parent, [float(v) for v in include.findtext('pose').split()])
        actual[include.findtext('name')] = bbox['bounds'] + [bbox['z_min'],bbox['z_max']]
    documented = {entry['name']: entry['bounds'] + [entry['z_min'], entry['z_max']]
                  for entry in layout['obstacles']}
    assert actual.keys() == documented.keys(), 'collision metadata does not match world objects'
    for name, values in actual.items():
        assert all(abs(a-b) < 1e-5 for a, b in zip(values, documented[name])), name + ': collision bounds changed'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    site = args.root / 'site'
    car = args.root / 'car'
    world_path = site / 'worlds/indoor_site.sdf'
    os.environ['SDF_PATH'] = str(site / 'worlds') + os.pathsep + os.environ.get('SDF_PATH', '')
    world = ET.parse(world_path).getroot().find('world')
    assert world is not None and world.get('name') == 'indoor_site'
    run('ign', 'sdf', '-k', str(world_path))
    assert all(uri.text.startswith('../models/') for uri in world.findall('.//uri')), 'world assets must use local packaged model paths'
    systems = {plugin.get('name').split('::')[-1] for plugin in world.findall('plugin')}
    assert {'Physics', 'SceneBroadcaster', 'UserCommands', 'Sensors', 'Imu'} <= systems
    models = world.findall('model')
    names = [model.get('name') for model in models]
    assert len(names) == len(set(names)), 'duplicate world model names'
    assert len(models) >= 100, 'site is unexpectedly sparse'
    layout = json.loads((site / 'config/layout.json').read_text())
    assert math.prod(layout['size']) >= 1000, 'site must be a large indoor environment'
    assert len(layout['rooms']) >= 12
    verify_collision_metadata(world, layout, site)
    report = {'world_models': len(models) + len(world.findall('include')),
              'prop_instances': len(world.findall('include')), 'area_m2': math.prod(layout['size']),
              'navigation': connectivity(layout)}
    from validate_props import validate as validate_props
    report['props'] = validate_props(site)

    urdf = run('xacro', str(car / 'urdf/car.urdf.xacro'))
    with tempfile.TemporaryDirectory(prefix='indoor-assets-') as directory:
        urdf_path = Path(directory) / 'car.urdf'
        urdf_path.write_text(urdf)
        sdf = run('ign', 'sdf', '-p', str(urdf_path))
        sdf_path = Path(directory) / 'car.sdf'
        sdf_path.write_text(sdf)
        run('ign', 'sdf', '-k', str(sdf_path))
    robot = ET.fromstring(urdf)
    links = {link.get('name') for link in robot.findall('link')}
    joints = {joint.get('name'): joint for joint in robot.findall('joint')}
    parents = {joint.find('child').get('link'): joint.find('parent').get('link')
               for joint in joints.values()}
    assert len(parents) == len(links) - 1, 'robot must have one connected TF tree'
    for link in links:
        trail = set()
        cursor = link
        while cursor in parents:
            assert cursor not in trail, 'TF cycle detected'
            trail.add(cursor)
            cursor = parents[cursor]
        assert cursor == 'base_footprint', 'unexpected TF root: ' + cursor

    model = ET.fromstring(sdf).find('model')
    sensors = model.findall('.//sensor')
    counts = {typ: sum(s.get('type') == typ for s in sensors)
              for typ in ('gpu_lidar', 'rgbd_camera', 'camera', 'imu')}
    assert counts == {'gpu_lidar': 1, 'rgbd_camera': 1, 'camera': 2, 'imu': 1}, counts
    lidar = next(s for s in sensors if s.get('type') == 'gpu_lidar')
    scan = lidar.find('lidar/scan')
    assert int(scan.findtext('vertical/samples')) >= 64, 'expected a dense 64-layer 3D lidar'
    assert float(scan.findtext('vertical/max_angle')) > float(scan.findtext('vertical/min_angle'))
    assert float(scan.findtext('vertical/min_angle')) <= -0.785, 'vertical FOV needs downward ground coverage'
    assert float(scan.findtext('vertical/max_angle')) >= 0.52, 'vertical FOV needs upward 3D coverage'
    assert float(scan.findtext('horizontal/max_angle')) - float(scan.findtext('horizontal/min_angle')) >= 6.28
    for sensor in sensors:
        frame = sensor.findtext('ignition_frame_id')
        assert frame in links, f'{sensor.get("name")}: message frame {frame!r} missing from URDF'
    stereo = sorted((s for s in sensors if s.get('type') == 'camera'), key=lambda s: s.get('name'))
    poses = [[float(v) for v in s.findtext('pose').split()] for s in stereo]
    baseline = math.dist(poses[0][:3], poses[1][:3])
    assert abs(baseline - 0.05) < 1e-6, f'stereo baseline {baseline} != 0.05 m'
    assert all(s.findtext('camera/image/format') == 'L8' for s in stereo)
    assert stereo[0].findtext('camera/lens/projection/tx') != stereo[1].findtext('camera/lens/projection/tx'), 'stereo calibration must encode baseline'
    stereo_parents = [link for link in model.findall('link')
                      if any(s.get('type') == 'camera' for s in link.findall('sensor'))]
    assert len(stereo_parents) == 1, 'stereo pair must share a Gazebo physical link'
    assert not stereo_parents[0].findall("sensor[@type='rgbd_camera']"), \
        'Fortress auto-baseline would mix RGB-D with the stereo pair'
    assert 'left' in stereo[0].findtext('topic') and 'right' in stereo[1].findtext('topic'), \
        'Fortress requires left/right topic hints for independent sensor creation order'
    for sensor in stereo:
        frame = sensor.findtext('camera/optical_frame_id')
        assert frame == sensor.findtext('ignition_frame_id') and frame in links
    diff = next(plugin for plugin in model.findall('plugin') if plugin.get('name').endswith('DiffDrive'))
    assert diff.findtext('left_joint') in joints and diff.findtext('right_joint') in joints
    assert diff.findtext('frame_id') == 'odom'
    assert diff.findtext('child_frame_id') == 'base_footprint'

    bridge = yaml.safe_load((car / 'config/bridge.yaml').read_text())
    topics = {item['ros_topic_name']: item for item in bridge}
    assert len(topics) == len(bridge), 'duplicate ROS topic in bridge'
    assert topics['/cmd_vel']['direction'] == 'ROS_TO_GZ'
    assert topics['/cmd_vel']['gz_topic_name'] == diff.findtext('topic')
    assert topics['/odom']['gz_topic_name'] == diff.findtext('odom_topic')
    assert topics['/tf']['gz_topic_name'] == diff.findtext('tf_topic')
    assert all(t['direction'] == 'GZ_TO_ROS' for name, t in topics.items() if name != '/cmd_vel')
    assert sum(t['ros_type_name'] == 'sensor_msgs/msg/Image' for t in bridge) >= 4
    rgbd = next(s for s in sensors if s.get('type') == 'rgbd_camera')
    imu = next(s for s in sensors if s.get('type') == 'imu')
    expected_sensor_topics = {
        '/car/lidar/points': lidar.findtext('topic') + '/points',
        '/car/camera/color/image_raw': rgbd.findtext('topic') + '/image',
        '/car/camera/color/camera_info': rgbd.findtext('topic') + '/camera_info',
        '/car/camera/depth/image_rect_raw': rgbd.findtext('topic') + '/depth_image',
        '/car/camera/depth/camera_info': rgbd.findtext('topic') + '/camera_info',
        '/car/camera/depth/points': rgbd.findtext('topic') + '/points',
        '/car/camera/imu': imu.findtext('topic'),
    }
    for index, sensor in enumerate(stereo, 1):
        expected_sensor_topics[f'/car/camera/infra{index}/image_raw'] = sensor.findtext('topic')
        expected_sensor_topics[f'/car/camera/infra{index}/camera_info'] = sensor.findtext('camera/camera_info_topic')
    for ros_topic, gz_topic in expected_sensor_topics.items():
        assert topics[ros_topic]['gz_topic_name'] == gz_topic, f'{ros_topic}: sensor/bridge mismatch'
    clock = yaml.safe_load((args.root / 'bringup/config/clock.yaml').read_text())
    assert '/clock' not in topics, 'only bringup should publish the simulation clock by default'
    assert clock[0]['gz_topic_name'] == '/world/indoor_site/clock'
    assert clock[0]['direction'] == 'GZ_TO_ROS'
    report.update(robot_links=len(links), sensors=counts, lidar_channels=int(scan.findtext('vertical/samples')),
                  stereo_baseline_m=baseline, ros_bridges=len(bridge), ok=True)
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
