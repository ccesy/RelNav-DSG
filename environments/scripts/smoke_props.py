#!/usr/bin/env python3
"""Exercise actual converted props in a private Gazebo Fortress physics world.

Starts and stops only its own process group and uses a unique transport partition.
All rigid props must settle on a floor. A force-driven box then physically pushes
one YCB object; no force/teleport is applied to that object. Cabinet joint opening,
limit enforcement and closing are measured from Gazebo joint-state messages.
This checks physics, not rendered appearance or the ROS bridge.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid
import xml.etree.ElementTree as ET


def node(parent, tag, text=None, **attrs):
    element = ET.SubElement(parent, tag, attrs)
    if text is not None:
        element.text = str(text)
    return element


def read_model(path):
    model = ET.parse(path).getroot().find('model')
    assert model is not None
    return model


def write_world(paths, output, rigid_only=False):
    root = ET.Element('sdf', version='1.9')
    world = node(root, 'world', name='props_validation')
    physics = node(world, 'physics', name='physics', type='ignored')
    node(physics, 'max_step_size', '.002')
    node(physics, 'real_time_factor', '1')
    node(world, 'gravity', '0 0 -9.81')
    for file, name in [('physics', 'Physics'), ('user-commands', 'UserCommands'),
                       ('scene-broadcaster', 'SceneBroadcaster'),
                       ('apply-link-wrench', 'ApplyLinkWrench')]:
        node(world, 'plugin', filename=f'ignition-gazebo-{file}-system',
             name=f'ignition::gazebo::systems::{name}')
    ground = node(world, 'model', name='ground')
    node(ground, 'static', 'true')
    link = node(ground, 'link', name='body')
    geom = node(node(link, 'collision', name='ground'), 'geometry')
    plane = node(geom, 'plane')
    node(plane, 'normal', '0 0 1')
    node(plane, 'size', '100 100')
    rigid = []
    articulated = []
    # Choose a box-shaped YCB object first: pushing it gives reproducible contact.
    paths = sorted(paths, key=lambda p: (not ('cracker_box_large' in str(p)),
                                         not ('cracker' in str(p) or 'sugar' in str(p)), str(p)))
    for i, path in enumerate(paths):
        model = read_model(path)
        name = model.get('name')
        movable = [j for j in model.findall('joint') if j.get('type') != 'fixed']
        if rigid_only and movable:
            continue
        include = node(world, 'include')
        node(include, 'uri', str(path.resolve()))
        node(include, 'name', name)
        node(include, 'pose', f'0 {i*3} 0.02 0 0 0')
        if movable:
            controllers = [p for p in model.findall('plugin')
                           if p.get('name', '').endswith('JointPositionController')]
            publisher = next(p for p in model.findall('plugin')
                             if p.get('name', '').endswith('JointStatePublisher'))
            for controller in controllers:
                jname = controller.findtext('joint_name')
                joint = next(j for j in movable if j.get('name') == jname)
                articulated.append({'name': name, 'joint': jname,
                                    'command_topic': controller.findtext('topic'),
                                    'state_topic': publisher.findtext('topic'),
                                    'lower': float(joint.findtext('axis/limit/lower')),
                                    'upper': float(joint.findtext('axis/limit/upper'))})
        else:
            rigid.append({'name': name, 'initial_position': [0, i*3, .02]})
    assert rigid and (articulated or rigid_only), 'Both rigid and articulated imported props are required'
    pusher = node(world, 'model', name='contact_pusher')
    node(pusher, 'pose', f'-.3 {rigid[0]["initial_position"][1]} .16 0 0 0')
    link = node(pusher, 'link', name='body')
    inertial = node(link, 'inertial')
    node(inertial, 'mass', '5')
    inertia = node(inertial, 'inertia')
    for key, val in [('ixx', '.1875'), ('iyy', '.05417'), ('izz', '.16667')]:
        node(inertia, key, val)
    collision = node(link, 'collision', name='body')
    node(node(node(collision, 'geometry'), 'box'), 'size', '.2 .6 .3')
    ode = node(node(node(collision, 'surface'), 'friction'), 'ode')
    node(ode, 'mu', '.05')
    node(ode, 'mu2', '.05')
    ET.indent(root, space='  ')
    ET.ElementTree(root).write(output, encoding='utf-8', xml_declaration=True)
    return rigid, articulated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site', type=Path, default=Path(__file__).resolve().parents[1] / 'site')
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).resolve().parents[1] / '.runtime/props')
    parser.add_argument('--rigid-only', action='store_true', help='Only validate rigid prop physics')
    args = parser.parse_args()
    args.site = args.site.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    world_path = output / 'physics-test.sdf'
    paths = list((args.site / 'models').glob('ms_*/model.sdf'))
    cabinet = args.site / 'models/interactive_drawer_cabinet/model.sdf'
    if cabinet.exists():
        paths.append(cabinet)
    rigid, articulated = write_world(paths, world_path,
                                    rigid_only=args.rigid_only)
    env = dict(os.environ, IGN_PARTITION='props-validation-' + uuid.uuid4().hex,
               IGN_GAZEBO_RESOURCE_PATH=str(args.site / 'models'))
    report = {'ok': False, 'world': str(world_path), 'partition': env['IGN_PARTITION'],
              'rigid': [], 'articulated': [], 'method': 'physical contact pusher + joint feedback'}
    report['validation_scope'] = 'rigid_only' if args.rigid_only else 'rigid_and_articulated'

    def run(command, timeout=12):
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=timeout)
        if result.returncode:
            raise RuntimeError(f'{command}: {result.stdout}\n{result.stderr}')
        return result.stdout

    def message(topic):
        raw = run(['ign', 'topic', '-e', '-t', topic, '-n', '1', '--json-output'])
        for line in raw.splitlines():
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
        raise RuntimeError(f'No JSON from {topic}: {raw[:300]}')

    def poses():
        data = message('/world/props_validation/pose/info')
        return {p['name']: p.get('position', {}) for p in data.get('pose', []) if p.get('name')}

    def xyz(p):
        return [p.get(axis, 0.0) for axis in ('x', 'y', 'z')]

    def publish(topic, kind, body):
        run(['ign', 'topic', '-t', topic, '-m', kind, '-p', body])

    def joint_position(art):
        data = message(art['state_topic'])
        joint = next(j for j in data.get('joint', []) if j.get('name') == art['joint'])
        return joint.get('axis1', {}).get('position', 0.0)

    def await_joint(art, target, tolerance, timeout=45):
        deadline = time.monotonic() + timeout
        measured = joint_position(art)
        stable = 0
        while time.monotonic() < deadline:
            stable = stable + 1 if abs(measured - target) <= tolerance else 0
            if stable >= 2:
                return measured
            time.sleep(.2)
            measured = joint_position(art)
        return measured

    process = None
    log = (output / 'physics.log').open('w')
    try:
        process = subprocess.Popen(['ign', 'gazebo', '-s', '-r', '-v', '3', str(world_path)],
                                   env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        start = time.monotonic()
        deadline = start + 30
        while True:
            if process.poll() is not None:
                raise RuntimeError(f'Gazebo exited {process.returncode}; see physics.log')
            try:
                before = poses()
                if all(p['name'] in before for p in rigid):
                    break
            except (RuntimeError, subprocess.TimeoutExpired):
                pass
            if time.monotonic() > deadline:
                raise RuntimeError('Gazebo pose stream did not become ready')
        time.sleep(2)
        before = poses()
        time.sleep(.6)
        settled = poses()
        for prop in rigid:
            p0, p1 = xyz(before[prop['name']]), xyz(settled[prop['name']])
            assert all(math.isfinite(v) for v in p1)
            assert -.05 <= p1[2] < 1.5, f'{prop["name"]}: fell through floor or exploded: {p1}'
            drift = math.dist(p0, p1)
            assert drift < .03, f'{prop["name"]}: not settled; drift={drift}'
            report['rigid'].append({'name': prop['name'], 'settled_pose': p1, 'settling_drift_m': drift})
        target = rigid[0]['name']
        before_push = xyz(settled[target])
        report['pusher_before'] = xyz(settled['contact_pusher'])
        publish('/world/props_validation/wrench/persistent', 'ignition.msgs.EntityWrench',
                'entity: {name: "contact_pusher", type: MODEL}, wrench: {force: {x: 30}}')
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            time.sleep(.3)
            after = poses()
            if math.dist(before_push[:2], xyz(after[target])[:2]) > .10:
                break
        publish('/world/props_validation/wrench/clear', 'ignition.msgs.Entity',
                'name: "contact_pusher", type: MODEL')
        after = poses()
        after_push = xyz(after[target])
        report['pusher_after'] = xyz(after['contact_pusher'])
        displacement = math.dist(before_push[:2], after_push[:2])
        report['contact_push'] = {'target': target, 'before': before_push,
                                  'after': after_push, 'displacement_m': displacement}
        assert displacement > .025, f'Contact pusher failed to move YCB object: {displacement} m'
        for art in articulated:
            initial = joint_position(art)
            target_position = art['lower'] + .65 * (art['upper'] - art['lower'])
            publish(art['command_topic'], 'ignition.msgs.Double', f'data: {target_position}')
            tolerance = .025
            opened = await_joint(art, target_position, tolerance)
            assert abs(opened - target_position) < tolerance, f'{art["name"]}: joint missed opening target {opened}'
            publish(art['command_topic'], 'ignition.msgs.Double', f'data: {art["upper"] + .2}')
            limit = await_joint(art, art['upper'], .02)
            assert art['lower'] - .02 <= limit <= art['upper'] + .02, 'Joint limit not enforced'
            rest = max(art['lower'], min(0, art['upper']))
            publish(art['command_topic'], 'ignition.msgs.Double', f'data: {rest}')
            closed = await_joint(art, rest, tolerance)
            assert abs(closed - rest) < tolerance, f'{art["name"]}: failed to return: {closed}'
            report['articulated'].append({**art, 'initial': initial, 'open_target': target_position,
                                          'opened': opened, 'limit_position': limit, 'closed': closed})
        report['ok'] = True
        report['wall_seconds'] = time.monotonic() - start
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=3)
        log.close()
        (output / 'physics-report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
