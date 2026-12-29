"""Test T12 process attribution with synthetic process snapshots only."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from monitor_t12 import stack_process, stack_rss


class ProcessAttribution(unittest.TestCase):
    def test_linux_names(self):
        for executable in ('component_container_mt', 'controller_server',
                           'cuda_elevation_node', 'rgbd_sync_relay_node'):
            self.assertTrue(stack_process(executable[:15], ['/opt/ros/bin/'+executable]))
            self.assertTrue(stack_process(executable[:15], None))
        for script in ('cuvslam_odom.py', 'patrol.py'):
            self.assertTrue(stack_process('python3', ['/usr/bin/python3.10', '-u', '/tmp/'+script]))
        self.assertFalse(stack_process('python3', ['python3', 'ros2', 'run', 'pkg', 'patrol.py']))
        self.assertFalse(stack_process('bash', ['bash', '-c', 'component_container_mt']))
        self.assertFalse(stack_process('python3', ['python3', '-c', 'patrol.py']))
        self.assertFalse(stack_process('python3', []))

    @patch('monitor_t12.psutil.process_iter')
    def test_one_sample_per_pid(self, processes):
        info = dict(name='python3', cmdline=['python3', 'patrol.py', 'patrol.py'])
        processes.return_value = [SimpleNamespace(info=dict(info, memory_info=SimpleNamespace(rss=1024))),
                                  SimpleNamespace(info=dict(info, memory_info=None))]
        self.assertEqual(list(stack_rss()), [1024])


if __name__ == '__main__':
    unittest.main()
