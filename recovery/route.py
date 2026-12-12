"""One isolated simulation, with estimator identity checked before starting Gazebo."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import rclpy
from ament_index_python.packages import get_package_prefix

from verify import root, environment, digest

work = root / '.local/run'
exe = root / '.local/install/lib/ov_msckf/run_subscribe_msckf'
plugin = (environment / 'install/indoor_go2/lib/libgo2_locomotion.so').resolve()


def save(name, obj):
    (work / name).write_text(json.dumps(obj, indent=2))


def mapped(pid, token):
    lines = Path(f'/proc/{pid}/maps').read_text().splitlines()
    return {Path(row.split(maxsplit=5)[5]) for row in lines if token in row}


def check_estimator(pid):
    expected = {root / path: sha for sha, path in
                (line.split() for line in (root / '.local/proof/build.sha256').read_text().splitlines())}
    paths = mapped(pid, '/libov_') | {Path(f'/proc/{pid}/exe').resolve()}
    if {p: digest(p) for p in paths} != expected:
        raise RuntimeError(f'Unexpected estimator or libraries: {paths}')
    save('loaded.json', {str(p): digest(p) for p in sorted(paths)})


def simulation_processes():
    result = {}
    partition = b'IGN_PARTITION=' + os.environ['IGN_PARTITION'].encode()
    for proc in Path('/proc').glob('[0-9]*'):
        if int(proc.name) in (os.getpid(), os.getppid()):
            continue
        try:
            if partition in (proc / 'environ').read_bytes().split(b'\0'):
                result[int(proc.name)] = (proc / 'comm').read_text().strip()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return result


def preflight():
    if os.environ['ROS_LOCALHOST_ONLY'] != '1' or os.environ['IGN_IP'] != '127.0.0.1':
        raise RuntimeError('Local isolation required')
    for pkg in ('indoor_go2', 'indoor_bringup', 'indoor_site'):
        if Path(get_package_prefix(pkg)) != environment / 'install' / pkg:
            raise RuntimeError(pkg)
    rclpy.init()
    node = rclpy.create_node('clean_preflight')
    for _ in range(15):
        rclpy.spin_once(node, timeout_sec=0.1)
    nodes = node.get_node_names_and_namespaces()
    node.destroy_node()
    rclpy.shutdown()
    if nodes != [('clean_preflight', '/')] or simulation_processes():
        raise RuntimeError(f'Occupied domain or partition {nodes}')
    return nodes


def main():
    nodes = preflight()
    work.mkdir()
    for p in (root / 'recovery/config').glob('*.yaml'):
        text = p.read_text().replace('"vio_', f'"{work}/vio_')
        (work / p.name).write_text(text)
    cmd = [str(exe), '--ros-args', '-r', '__ns:=/ov_msckf', '-r', '__node:=ov_msckf']
    params = dict(config_path=work / 'openvins.yaml', use_sim_time='true', odom_frame_id='odom',
                  base_frame_id='base_link', T_base_imu_xyz_m='[0.327,0.0,0.055]',
                  T_base_imu_quat_xyzw='[0.0,0.0,0.0,1.0]', publish_global_to_imu_tf='true',
                  publish_calibration_tf='false', save_total_state='true',
                  filepath_est=work / 'state_estimate.txt', filepath_std=work / 'state_std.txt')
    for key, value in params.items():
        cmd += ['-p', f'{key}:={value}']
    sim = ('ros2 launch indoor_bringup simulation.launch.py robot:=go2 locomotion:=true '
           'ground_truth_topics:=true gui:=false headless_rendering:=true '
           'camera_width:=424 camera_height:=240 camera_rate:=15 imu_rate:=500').split()
    commands = {name: [sys.executable, str(root / f'recovery/{name}.py')] for name in ('observe', 'drive')}
    commands.update(estimator=cmd, gazebo=sim)
    save('entry.json', dict(nodes=nodes, commands=commands, isolation={k: os.environ[k] for k in
         ('ROS_DOMAIN_ID', 'ROS_LOCALHOST_ONLY', 'IGN_PARTITION', 'GZ_PARTITION', 'IGN_IP', 'GZ_IP')}))
    procs = {}
    start = time.monotonic()

    def launch(name):
        with open(work / (name + '.log'), 'x') as log:
            procs[name] = subprocess.Popen(commands[name], cwd=work, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
        print(name, procs[name].pid, time.time(), flush=True)

    def check_running():
        for name, p in procs.items():
            if p.poll() is not None and (name != 'drive' or p.returncode):
                raise RuntimeError((name, p.returncode))
        if shutil.disk_usage(work).free < 1_200_000_000:
            raise RuntimeError('Disk reserve reached')

    try:
        for name in ('observe', 'drive', 'estimator'):
            launch(name)
        while True:
            check_running()
            log = (work / 'estimator.log').read_text(errors='replace')
            if (all((work / (n + '.ready')).exists() for n in ('observe', 'drive'))
                    and 'zero_velocity_update: 1' in log):
                break
            if time.monotonic() - start > 20:
                raise RuntimeError('Missing estimator mode or subscription evidence')
            time.sleep(0.1)
        check_estimator(procs['estimator'].pid)
        launch('gazebo')
        checked = False
        while procs['drive'].poll() is None:
            check_running()
            if not checked and (work / 'graph_3.json').exists():
                check_estimator(procs['estimator'].pid)
                processes = simulation_processes()
                plugins = set()
                for pid in processes:
                    try:
                        plugins.update(mapped(pid, 'libgo2_locomotion.so'))
                    except (FileNotFoundError, ProcessLookupError):
                        continue
                if plugins != {plugin}:
                    raise RuntimeError(f'Unexpected plugin: {plugins}')
                save('physics.json', dict(processes=processes, plugin=str(plugin), sha256=digest(plugin)))
                checked = True
            if time.monotonic() - start > 480:
                raise RuntimeError('Simulation did not finish')
            time.sleep(0.2)
        check_running()
        if not checked:
            raise RuntimeError('Missing plugin evidence')
    finally:
        for name in ('drive', 'gazebo', 'estimator', 'observe'):
            if name not in procs:
                continue
            p = procs[name]
            if p.poll() is None:
                if name == 'observe':
                    (work / 'finish').touch()
                else:
                    p.send_signal(signal.SIGINT)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=12)
        codes = {k: p.returncode for k, p in procs.items()}
        remaining = simulation_processes()
        save('exit.json', dict(codes=codes, remaining=remaining, elapsed_s=time.monotonic() - start))
        print(codes, remaining, flush=True)
    if any(codes.values()) or remaining:
        raise RuntimeError('Check exit.json')


if __name__ == '__main__':
    main()
