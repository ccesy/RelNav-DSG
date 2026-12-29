#!/usr/bin/env python3
"""RI 无臂四足的 Fortress 自动回归与交互入口。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import uuid
import xml.etree.ElementTree as ET

import numpy as np
from build_model import build_model, put

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE/'.assets'
STAIRS = 18
POLICIES = {
    "sm50k": (ROOT / "ri_4438_supermimic/2026-12-18_14-36-53_701438_axis_symmetry_50k/policy.onnx",
              "a4adc1245ff8fd255866097495588b725b5f03e75c65af4ca09b57e9e5147f90"),
    "trot25k": (ROOT / "Quadruped_Sim2real/robot/ri_4530/policy/locomotion/trot/policy.onnx",
                "f3d7d8cb7ca8be5b0a6608dc7e9d4d43283b06629fbb10755966f3686b68c2f0"),
}


def make_world(args, folder):
    policy, digest = POLICIES[args.policy]
    if hashlib.sha256(policy.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Policy does not match the tested RI contract: {policy}")
    model = build_model(ROOT, args.armature).find('model')
    plugin = model.find('plugin')
    put(plugin, 'policy_path', policy)
    if args.down:
        model.find('pose').text = f"0 0 {STAIRS*args.rise+.27} 0 0 0"
    if not args.live:
        # 默认使用固定命令。真值纠偏仅用于另行标注的楼梯对照组。
        put(plugin,'heading_feedback',int(args.heading_feedback))
        schedule = folder / 'commands.txt'
        schedule.write_text("0 0 0 0\n2 .65 0 0\n" + (
            f"{args.stair_seconds+2} 0 0 0\n" if args.rise else "7 0 0 .6\n10 0 0 0\n"))
        put(plugin, 'schedule', schedule)
        put(plugin, 'trace', folder/'trace.csv')
        for link in model.findall('link'):
            link.remove(link.find('visual'))
    else:
        states=ET.SubElement(model,'plugin',filename='ignition-gazebo-joint-state-publisher-system',
                             name='ignition::gazebo::systems::JointStatePublisher')
        put(states,'topic','/ri/joint_states')
        for joint in model.findall("joint[@type='revolute']"):
            put(states,'joint_name',joint.attrib['name'])
        model.append(ET.fromstring("""<plugin filename="ignition-gazebo-odometry-publisher-system"
          name="ignition::gazebo::systems::OdometryPublisher"><odom_frame>odom</odom_frame>
          <robot_base_frame>base_link</robot_base_frame><dimensions>3</dimensions>
          <odom_topic>/ri/odom</odom_topic><tf_topic>/ri/tf</tf_topic>
          <odom_publish_frequency>30</odom_publish_frequency></plugin>"""))
    if args.scene == "indoor":
        tree = ET.parse(HERE.parent/'site/worlds/indoor_site.sdf')
        world = tree.find('world')
        # 临时世界与原 site/worlds 路径不同，保留原模型的资源基准。
        for uri in world.findall('include/uri'):
            uri.text = (HERE.parent/'site/worlds'/uri.text).resolve(strict=True).as_uri()
        world.find('physics/max_step_size').text = "0.001"
        if not args.live:
            for item in world.findall('plugin'):
                if not item.get('filename').endswith('physics-system'):
                    world.remove(item)
    else:
        tree = ET.ElementTree(ET.fromstring("""<sdf version="1.9"><world name="ri_test">
          <gravity>0 0 -9.81</gravity><physics name="physics" type="ignored">
          <max_step_size>0.001</max_step_size><real_time_factor>0</real_time_factor></physics>
          <plugin filename="ignition-gazebo-physics-system" name="ignition::gazebo::systems::Physics"/>
          </world></sdf>"""))
        world = tree.find('world')
        if args.live:
            world.find('physics/real_time_factor').text = '1'
            world.append(ET.fromstring("""<plugin filename="ignition-gazebo-scene-broadcaster-system"
                  name="ignition::gazebo::systems::SceneBroadcaster"/>"""))
            world.append(ET.fromstring("""<light type="directional" name="sun">
              <direction>-0.6 0 -1</direction><diffuse>1 1 1 1</diffuse></light>"""))

        def block(name, x, length, h, top, width=4):
            geom = f'<geometry><box><size>{length} {width} {h}</size></box></geometry>'
            world.append(ET.fromstring(f"""<model name="{name}"><static>true</static>
              <pose>{x} 0 {top-h/2} 0 0 0</pose><link name="block">
              <collision name="solid">{geom}</collision><visual name="view">{geom}</visual>
              </link></model>"""))
        block('floor', 3, 40, .1, 0, 40)
        if args.rise:
            if args.down:
                block('landing', -1, 4, STAIRS*args.rise, STAIRS*args.rise)
            else:
                block('landing', 10.04, 8, STAIRS*args.rise, STAIRS*args.rise)
            for i in range(STAIRS-int(args.down)):
                h = args.rise * (STAIRS-i-1 if args.down else i+1)
                block(f'step{i}', 1+(i+.5)*.28, .28, h, h)
    world.append(model)
    tree.write(folder/'world.sdf', encoding='utf-8')


def report(args, folder, duration):
    r = np.genfromtxt(folder/'trace.csv', names=True, delimiter=',')
    if len(r) != duration*50 or not np.isfinite(r.view(float)).all():
        raise RuntimeError("Incomplete or invalid simulation trace")
    tilt = np.degrees(np.arccos(np.clip(np.cos(r['roll'])*np.cos(r['pitch']), -1, 1)))
    stop = r[r['t'] >= duration-1]
    speed = np.mean(np.hypot(stop['vx'],stop['vy']))
    x, y, z = [float(r[name][-1]) for name in ('x','y','z')]
    upright = tilt.max() < 60 and r['z'].min() > .12
    case = ('down' if args.down else 'up')+str(round(args.rise*100)) if args.rise else args.scene
    stats = dict(policy=args.policy, sha256=POLICIES[args.policy][1], case=case,
                 armature_approx=args.armature, duration_s=duration, samples=len(r),
                 xyz_m=[x,y,z], max_tilt_deg=float(tilt.max()), stop_speed_mps=float(speed),
                 peak_torque_nm=float(r['peak_nm'].max()), peak_joint_speed=float(r['peak_dq'].max()))
    if args.rise:
        z0 = 0 if args.down else STAIRS*args.rise
        passed = x > 6.04 and abs(r['y']).max()<2 and abs(z-z0-.25)<.1
    else:
        dx = r['x'][350]-r['x'][100]
        turn = np.unwrap(r['yaw'][350:501])
        stats.update(forward_m=float(dx), turn_rad=float(turn[-1]-turn[0]))
        passed = dx > 2 and turn[-1]-turn[0] > 1.
    stats['passed'] = bool(passed and upright and speed < .1 and r['peak_nm'].max() <= 10.)
    stats['heading_feedback'] = args.heading_feedback
    stats['max_abs_y_m'] = float(abs(r['y']).max())
    args.output.mkdir(exist_ok=True, parents=True)
    name = args.output/(args.policy+'_'+case)
    name.with_suffix('.json').write_text(json.dumps(stats,indent=2)+'\n')
    name.with_suffix('.csv').write_bytes((folder/'trace.csv').read_bytes())
    print(json.dumps(stats))
    return 0 if stats['passed'] else 1


def shutdown(process):
    if process.poll() is None:
        os.killpg(process.pid,signal.SIGINT)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL)
            process.wait()


def bridge_session(sim, args, env, folder):
    # ROS 桥只在交互与接口测试中启用，真值不进入 SLAM。
    world='indoor_site' if args.scene=='indoor' else 'ri_test'
    clock=(HERE.parent/'bringup/config/clock.yaml').read_text().replace('indoor_site',world)
    config=folder/'bridge.yaml'
    config.write_text((HERE/'bridge.yaml').read_text()+'\n'+clock)
    bridge=['/opt/ros/humble/lib/ros_gz_bridge/parameter_bridge','--ros-args',
            '-p',f'config_file:={config}']
    with subprocess.Popen(bridge,env=env,start_new_session=True) as proc:
        try:
            if args.ros_test:
                return subprocess.run(['/usr/bin/python3','-B',HERE/'scripts/ros_probe.py',args.policy],
                                      env=env,timeout=60).returncode
            while sim.poll() is None:
                if proc.poll() is not None:
                    raise RuntimeError('RI ROS bridge exited')
                try:
                    sim.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    continue
            return sim.returncode
        finally:
            shutdown(proc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', choices=POLICIES, default='sm50k')
    parser.add_argument('--scene', choices=('flat','indoor'), default='flat')
    parser.add_argument('--armature', type=float, choices=(0.,.008234), default=0.)
    parser.add_argument('--rise', type=float, choices=(0.,.10,.15,.17), default=0.)
    parser.add_argument('--down',action='store_true')
    parser.add_argument('--live',action='store_true',help="Read /ri/cmd_vel from Gazebo Transport")
    parser.add_argument('--ros-test',action='store_true',help="Run ROS Twist and timeout smoke test")
    parser.add_argument('--gui',action='store_true')
    parser.add_argument('--heading-feedback',action='store_true')
    parser.add_argument('--stair-seconds',type=int,choices=(15,20),default=15)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.ros_test:
        if args.scene!='flat' or args.gui or args.rise:
            parser.error('Use --ros-test on a headless flat world')
        args.live=True
    if args.heading_feedback and (args.live or not args.rise):
        parser.error("Heading feedback is a stairs-only simulation experiment")
    if args.output is None:
        variant='a0' if not args.armature else 'a.008234'
        args.output=HERE/'results/gazebo'/variant
        if args.heading_feedback:
            args.output /= 'heading_feedback'
        if args.stair_seconds != 15:
            args.output /= f'walk_{args.stair_seconds}s'
    if (args.down and not args.rise) or (args.rise and args.scene!='flat') or (args.gui and not args.live):
        parser.error("Use --down with --rise, stairs on flat scene, --gui with --live")
    env = dict(os.environ, IGN_IP='127.0.0.1', IGN_PARTITION='ri_'+uuid.uuid4().hex)
    if args.live:
        env.update(ROS_LOCALHOST_ONLY='1',ROS_DOMAIN_ID='166')
    for key, folder in [('IGN_GAZEBO_SYSTEM_PLUGIN_PATH',HERE/'.build'),
                        ('IGN_GAZEBO_RESOURCE_PATH',HERE.parent/'site/models')]:
        env[key] = os.pathsep.join(filter(None,[str(folder),env.get(key)]))
    with tempfile.TemporaryDirectory(dir=HERE/'.build') as tmp:
        folder = Path(tmp)
        make_world(args, folder)
        duration = args.stair_seconds+4 if args.rise else 12
        cmd = ['ign','gazebo','-r','-v','2']
        if not args.gui:
            cmd.append('-s')
        if not args.live:
            cmd += ['--iterations',str(duration*1000)]
        cmd.append(str(folder/'world.sdf'))
        if args.live:
            print(f"export IGN_PARTITION={env['IGN_PARTITION']} IGN_IP=127.0.0.1",flush=True)
            print("export ROS_DOMAIN_ID=166 ROS_LOCALHOST_ONLY=1",flush=True)
        with subprocess.Popen(cmd,env=env,start_new_session=True) as sim:
            try:
                if args.live:
                    return bridge_session(sim,args,env,folder)
                rc = sim.wait(timeout=300)
            finally:
                shutdown(sim)
            if rc:
                raise subprocess.CalledProcessError(rc,cmd)
        return 0 if args.live else report(args,folder,duration)


if __name__=='__main__':
    raise SystemExit(main())
