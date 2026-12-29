#!/usr/bin/env python3
"""Offline checks for the real Go2 model, standing controls and head D435i.

Source the project's install/setup.bash before running to resolve xacro includes.
This verifies structure and parameters, not stable walking or live sensor output.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import yaml


JOINTS = {f'{leg}_{joint}_joint' for leg in ('FL', 'FR', 'RL', 'RR')
          for joint in ('hip', 'thigh', 'calf')}
OPTICAL_FRAMES = {'camera_color_optical_frame', 'camera_depth_optical_frame',
                  'camera_infra1_optical_frame', 'camera_infra2_optical_frame'}


def run(*command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise AssertionError(f'{" ".join(map(str, command))}:\n{result.stdout}\n{result.stderr}')
    return result.stdout


def pose(text):
    return list(map(float, text.split()))


def resolve_mesh(uri, root):
    if uri.startswith('package://'):
        package, relative = uri[len('package://'):].split('/', 1)
        if package == 'indoor_go2':
            path = root / relative
        else:
            from ament_index_python.packages import get_package_share_directory
            path = Path(get_package_share_directory(package)) / relative
    elif uri.startswith('file://'):
        path = Path(uri[len('file://'):])
    elif '://' in uri:
        raise AssertionError(f'Unsupported/network model dependency: {uri}')
    else:
        path = Path(uri)
        if not path.is_absolute():
            path = root / 'urdf' / path
    assert path.is_file(), f'Missing mesh: {path}'
    assert path.stat().st_size > 100, f'Empty/placeholder mesh: {path}'
    return path


def positive_inertia(inertia):
    fields = ('ixx', 'iyy', 'izz', 'ixy', 'ixz', 'iyz')
    values = [float(inertia.get(k, inertia.findtext(k, '0'))) for k in fields]
    assert all(math.isfinite(x) for x in values)
    a, b, c, d, e, f = values
    assert a > 0 and a*b-d*d > 0
    assert a*b*c + 2*d*e*f - a*f*f - b*e*e - c*d*d > 0


def validate(root, urdf_path=None):
    root = root.resolve()
    if urdf_path:
        urdf_text = urdf_path.read_text()
    else:
        urdf_text = run('xacro', str(root / 'urdf/go2.urdf.xacro'),
                        'mesh_root:=' + (root / 'meshes').as_uri())
    robot = ET.fromstring(urdf_text)
    assert robot.tag == 'robot'
    links = {e.get('name'): e for e in robot.findall('link')}
    joints = {e.get('name'): e for e in robot.findall('joint')}
    active = {name: j for name, j in joints.items() if j.get('type') != 'fixed'}
    assert set(active) == JOINTS, f'Expected 12 Go2 leg joints, got {sorted(active)}'
    parents = {j.find('child').get('link'): j.find('parent').get('link')
               for j in joints.values()}
    assert len(parents) == len(links)-1, 'Expected one connected robot tree'
    for name in links:
        trail = set()
        cursor = name
        while cursor in parents:
            assert cursor not in trail, 'Kinematic loop'
            trail.add(cursor)
            cursor = parents[cursor]
        assert cursor == 'base_link', f'Unexpected root: {cursor}'
    assert OPTICAL_FRAMES <= links.keys()

    mesh_paths = {resolve_mesh(e.get('filename'), root)
                  for e in robot.findall('.//mesh')}
    assert len(mesh_paths) >= 4, 'Expected real torso/leg mesh resources'
    limits = {}
    for name, joint in active.items():
        limit = joint.find('limit')
        lo, hi, effort = [float(limit.get(k)) for k in ('lower', 'upper', 'effort')]
        assert all(math.isfinite(x) for x in (lo, hi, effort)) and lo < hi and effort > 0
        assert lo <= 0 <= hi, f'{name}: standing zero position must lie within limits'
        limits[name] = [lo, hi]
    for name, link in links.items():
        inertial = link.find('inertial')
        if inertial is not None:
            mass = float(inertial.find('mass').get('value'))
            if mass == 0:
                assert name in parents and not link.findall('collision') and not link.findall('visual'), \
                    f'{name}: zero mass only permitted on a fixed frame'
                assert next(j for j in joints.values() if j.find('child').get('link') == name).get('type') == 'fixed'
                continue
            assert mass > 0, name
            positive_inertia(inertial.find('inertia'))

    # Compare every original rigid shape, local offset and joint attachment.
    # This prevents a false stair pass by shrinking feet, shins or the torso.
    source = ET.parse(root / 'assets/go2_upstream.urdf').getroot()
    collision_count = 0
    for original in source.findall('link'):
        name = original.get('name')
        current = links['base_link' if name == 'base' else name]
        old, new = original.findall('collision'), current.findall('collision')
        assert len(old) == len(new), name
        for a, b in zip(old, new):
            assert a.find('origin').attrib == b.find('origin').attrib, name
            assert a.find('geometry')[0].tag == b.find('geometry')[0].tag, name
            assert a.find('geometry')[0].attrib == b.find('geometry')[0].attrib, name
            collision_count += 1
    for original in source.findall('joint'):
        name = original.get('name')
        old, new = original.find('origin'), joints[name].find('origin')
        if old is not None:
            assert old.get('xyz') == new.get('xyz'), name
            if name not in active:
                assert old.get('rpy') == new.get('rpy'), name
        if name in active:
            effort = float(active[name].find('limit').get('effort'))
            assert effort == (45.43 if 'calf' in name else 23.7), name
    mount = joints['camera_joint']
    assert mount.find('parent').get('link') == 'base_link'
    xyz = pose(mount.find('origin').get('xyz'))
    assert .28 <= xyz[0] <= .42 and abs(xyz[1]) < .02 and 0 <= xyz[2] <= .12, \
        f'D435i should sit at front head/eyes: {xyz}'
    # Optical joints stay in RDF. The entire housing now looks down 15°.
    rpy = pose(mount.find('origin').get('rpy', '0 0 0'))
    assert math.dist(rpy, (0, math.radians(15), 0)) < 1e-8
    for frame in ('camera_color_optical_frame', 'camera_infra1_optical_frame',
                  'camera_infra2_optical_frame'):
        rpy = pose(joints[frame + '_joint'].find('origin').get('rpy'))
        assert max(abs(a-b) for a,b in zip(rpy,[-math.pi/2,0,-math.pi/2])) < 1e-6

    with tempfile.TemporaryDirectory(prefix='go2-assets-') as tmp:
        urdf = Path(tmp) / 'go2.urdf'
        urdf.write_text(urdf_text)
        sdf_text = run('ign', 'sdf', '-p', str(urdf))
        sdf = Path(tmp) / 'go2.sdf'
        sdf.write_text(sdf_text)
        run('ign', 'sdf', '-k', str(sdf))
    model = ET.fromstring(sdf_text).find('model')
    assert model is not None and model.findtext('static', 'false') == 'false'
    for link in model.findall('link'):
        assert float(link.findtext('inertial/mass', '0')) > 0, link.get('name')
        positive_inertia(link.find('inertial/inertia'))
    assert all(j.findtext('parent') != 'world' for j in model.findall('joint')), \
        'Quadruped must stand through contacts, not a world anchor'
    plugins = model.findall('plugin')
    controllers = [p for p in plugins if p.get('name', '').endswith('JointPositionController')]
    assert {p.findtext('joint_name') for p in controllers} == JOINTS
    for p in controllers:
        name = p.findtext('joint_name')
        assert p.findtext('topic') == f'/go2/joints/{name}/cmd_pos'
        assert float(p.findtext('p_gain', '0')) > 0
        assert p.findtext('use_velocity_commands', 'false').lower() not in ('true', '1'), \
            'Standing controller should apply forces, not bypass contact dynamics'
        target = float(p.findtext('initial_position', '0'))
        assert limits[name][0] <= target <= limits[name][1]
    odom = next(p for p in plugins if p.get('name', '').endswith('OdometryPublisher'))
    assert odom.findtext('dimensions') == '3', 'Standing validation needs 3D odometry'
    assert odom.findtext('odom_frame') == 'odom' and odom.findtext('robot_base_frame') == 'base_link'
    assert odom.findtext('odom_topic') == '/go2/odom' and odom.findtext('tf_topic') == '/go2/tf'

    sensors = model.findall('.//sensor')
    counts = {kind: sum(s.get('type') == kind for s in sensors)
              for kind in ('rgbd_camera', 'camera', 'imu')}
    assert counts == {'rgbd_camera': 1, 'camera': 2, 'imu': 1}, counts
    for s in sensors:
        assert s.findtext('ignition_frame_id') in links
    stereo = sorted((s for s in sensors if s.get('type') == 'camera'), key=lambda s:s.get('name'))
    positions = [pose(s.findtext('pose'))[:3] for s in stereo]
    baseline = math.dist(*positions)
    assert abs(baseline-.05) < 1e-6
    assert all(s.findtext('camera/image/format') == 'L8' for s in stereo)
    stereo_links = [l for l in model.findall('link') if l.findall("sensor[@type='camera']")]
    assert len(stereo_links) == 1 and not stereo_links[0].findall("sensor[@type='rgbd_camera']")
    assert 'left' in stereo[0].findtext('topic') and 'right' in stereo[1].findtext('topic')
    left_tx = float(stereo[0].findtext('camera/lens/projection/tx'))
    right_tx = float(stereo[1].findtext('camera/lens/projection/tx'))
    right_fx = float(stereo[1].findtext('camera/lens/intrinsics/fx'))
    assert abs(left_tx) < 1e-8 and abs(-right_tx/right_fx-baseline) < 1e-6

    bridges = yaml.safe_load((root/'config/bridge.yaml').read_text())
    bridges += yaml.safe_load((root/'config/cloud_bridge.yaml').read_text())
    topics = {e['ros_topic_name']:e for e in bridges}
    assert len(topics) == len(bridges) and '/clock' not in topics
    assert topics['/cmd_vel']['direction'] == 'ROS_TO_GZ'
    assert topics['/cmd_vel']['gz_topic_name'] == '/go2/cmd_vel'
    for name in JOINTS:
        topic = topics[f'/go2/joints/{name}/cmd_pos']
        assert topic['direction'] == 'ROS_TO_GZ' and topic['ros_type_name'] == 'std_msgs/msg/Float64'
    rgbd = next(s for s in sensors if s.get('type') == 'rgbd_camera')
    imu = next(s for s in sensors if s.get('type') == 'imu')
    for sensor in stereo + [rgbd]:
        assert sensor.findtext('camera/image/width') == '848'
        assert sensor.findtext('camera/image/height') == '480'
        assert float(sensor.findtext('update_rate')) == 30
    assert float(imu.findtext('update_rate')) == 500
    expected = {'/odom':'/go2/odom','/tf':'/go2/tf','/joint_states':'/go2/joint_states',
                '/go2/camera/color/image_raw':rgbd.findtext('topic')+'/image',
                '/go2/camera/color/camera_info':rgbd.findtext('topic')+'/camera_info',
                '/go2/camera/depth/image_rect_raw':rgbd.findtext('topic')+'/depth_image',
                '/go2/camera/depth/camera_info':rgbd.findtext('topic')+'/camera_info',
                '/go2/camera/depth/points':rgbd.findtext('topic')+'/points',
                '/go2/camera/imu':imu.findtext('topic')}
    for i, sensor in enumerate(stereo, 1):
        expected[f'/go2/camera/infra{i}/image_raw'] = sensor.findtext('topic')
        expected[f'/go2/camera/infra{i}/camera_info'] = sensor.findtext('camera/camera_info_topic')
    for topic, gz_topic in expected.items():
        assert topics[topic]['gz_topic_name'] == gz_topic and topics[topic]['direction'] == 'GZ_TO_ROS'
    return {'ok':True, 'links':len(links), 'leg_joints':sorted(active),
            'upstream_collisions':collision_count, 'mesh_files':len(mesh_paths), 'camera_xyz_m':xyz, 'sensors':counts,
            'stereo_baseline_m':baseline, 'standing_controllers':len(controllers),
            'ros_bridges':len(bridges), 'odometry':'3D simulator ground truth'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path, default=Path(__file__).resolve().parents[1]/'go2')
    parser.add_argument('--urdf',type=Path, help='Already-expanded URDF, if xacro is not installed')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    report = validate(args.root,args.urdf)
    print(json.dumps(report,indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
