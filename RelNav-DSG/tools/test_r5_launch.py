"""Inspect real ROS launch actions, including nested control timers. No process is started."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from launch import LaunchContext
from launch.actions import TimerAction, ExecuteProcess
from launch_ros.actions import ComposableNodeContainer, Node
from relnav_bringup.runtime import description, build_actions, resolve_task, resolve_vx_max, controller_rewrites


def topology(sim, **kwargs):
    context = LaunchContext()
    for arg in description(sim).entities[:-1]:
        arg.execute(context)
    context.launch_configurations.update(kwargs)
    actions = build_actions(context, sim=sim)
    result = []
    for action in actions:
        if isinstance(action, TimerAction):
            actions.extend(action.actions)
        elif isinstance(action, ComposableNodeContainer):
            for component in action._ComposableNodeContainer__composable_node_descriptions:
                result.append(context.perform_substitution(component.node_plugin[0]).split('::')[-1])
        elif isinstance(action, Node):
            result.append(action.node_executable)
        elif isinstance(action, ExecuteProcess):
            result.append('llama-server')
    return result


class LaunchMatrix(unittest.TestCase):
    def test_moving_goal_defaults(self):
        prefix = 'controller_server.ros__parameters.FollowPath.'
        for task in ('patrol', 'reasoner', 'manual', 'click', resolve_task('odom_only', '')):
            vx = resolve_vx_max(task, 'auto')
            self.assertEqual(vx, .8 if task == 'follow' else .35)
            config = controller_rewrites(True, task, .35, vx)
            self.assertEqual(float(config[prefix+'vx_max']), vx)
            if task == 'follow':
                self.assertEqual(float(config[prefix+'GoalCritic.cost_weight']), 1.5)
                self.assertEqual(float(config[prefix+'GoalCritic.threshold_to_consider']), .15)
            else:
                self.assertNotIn(prefix+'GoalCritic.cost_weight', config)
            self.assertEqual(resolve_vx_max(task, '0.41'), .41)
        for invalid in ('0', 'nan', 'inf', '-1'):
            with self.assertRaises(ValueError):
                resolve_vx_max('follow', invalid)

    def test_matrix(self):
        tasks = {'manual': None, 'patrol': 'patrol.py', 'follow': 'TrackWamFollowNode',
                 'reasoner': 'ReasonerBridgeNode', 'click': 'click_goal.py'}
        with tempfile.TemporaryDirectory() as root:
            manifest = Path(root) / 'manifest.json'
            manifest.write_text(json.dumps(dict(map_version='v1', floor_id='F1')))
            before = hashlib.sha256(manifest.read_bytes()).digest()
            for sim in (True, False):
                for mode in ('mapping', 'localization', 'odom_only'):
                    for task in ('', *tasks):
                        with self.subTest(sim=sim, mode=mode, task=task):
                            if mode == 'odom_only' and task in ('patrol', 'reasoner', 'click'):
                                with self.assertRaises(ValueError):
                                    resolve_task(mode, task)
                                continue
                            names = topology(sim, mode=mode, task_mode=task, map_package_root=root,
                                             llama_server_bin='/tmp/example-llama-server')
                            active = task or dict(mapping='manual', localization='patrol',
                                                  odom_only='follow')[mode]
                            self.assertEqual([n for n in names if n in tasks.values()],
                                             [tasks[active]] if tasks[active] else [])
                            self.assertEqual('hydra_ros_node' in names, mode == 'mapping')
                            self.assertEqual('KeyframeBowComponent' in names, mode != 'odom_only')
                            self.assertEqual('relnav_pgo_node' in names, mode != 'odom_only')
                            self.assertEqual('TrtSegComponent' in names, mode != 'odom_only' or active == 'follow')
                            self.assertEqual('llama-server' in names, active == 'reasoner')
                            self.assertEqual('Nav2GoalBridgeNode' in names, active != 'manual')
                            for node in ('cuvslam_odom.py', 'rgbd_sync_relay_node', 'cuda_elevation_node'):
                                self.assertEqual(names.count(node), 1)
            light_off = topology(False, mode='localization', task_mode='patrol',
                                 map_package_root=root, enable_person_seg_in_loc='false')
            self.assertNotIn('TrtSegComponent', light_off)
            with self.assertRaises(ValueError):
                topology(False, mode='localization', map_package_root=root, patrol_ledger_path=root+'/unsafe.db')
            self.assertEqual(before, hashlib.sha256(manifest.read_bytes()).digest())
            self.assertEqual(list(Path(root).iterdir()), [manifest])


if __name__ == '__main__':
    unittest.main()
