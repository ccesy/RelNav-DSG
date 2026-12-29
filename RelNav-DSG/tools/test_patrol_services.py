"""ROS 2 patrol operations on an isolated single-visit fixture, no controller."""
import json
import os
from pathlib import Path
import signal
import subprocess
from tempfile import TemporaryDirectory
import time
import rclpy
from ament_index_python.packages import get_package_prefix
from relnav_msgs.srv import PatrolOperation
from std_srvs.srv import Trigger


def check():
    if os.getenv("ROS_LOCALHOST_ONLY") != "1" or os.getenv("ROS_DOMAIN_ID") != "176":
        raise RuntimeError("Run on localhost in ROS_DOMAIN_ID=176")
    rclpy.init()
    node = rclpy.create_node('test_patrol_ops')
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root/'route.json'
        path.write_text(json.dumps(dict(route_id='single', revision=1, map_version='v1', floor_id='F1',
            checkpoints=[dict(checkpoint_id='A', position_map=[1, 0, 0])])))
        script = Path(get_package_prefix('relnav_bringup'))/'lib/relnav_bringup/patrol.py'
        child = subprocess.Popen([script, '--ros-args', '-p', f'route_path:={path}', '-p',
                                  'run_immediately:=true', '-p', f'ledger_db_path:={root}/ledger.db',
                                  '-p', f'evidence_dir:={root}/photos'])

        def call(name, request=None):
            service = PatrolOperation if request else Trigger
            cl = node.create_client(service, '/relnav_patrol_node/'+name)
            assert cl.wait_for_service(timeout_sec=5), name
            future = cl.call_async(request or Trigger.Request())
            rclpy.spin_until_future_complete(node, future, timeout_sec=2.)
            node.destroy_client(cl)
            return future.result()
        try:
            for _ in range(10):
                answer = call('status')
                if answer.success:
                    break
                time.sleep(.1)
            assert answer.success, answer
            run_id = json.loads(answer.message)['run_id']
            for name in ['pause', 'takeover', 'release_takeover', 'retry', 'resume']:
                assert call(name).success, name
            for visit in [1, 0]:
                r = call('approve_skip', PatrolOperation.Request(run_id=run_id, visit_index=visit, reason='test'))
                assert r.success == (visit == 0), r
            print('Patrol services: status, pause, takeover, release, retry, resume, stale and current approval passed')
        finally:
            child.send_signal(signal.SIGINT)
            child.wait(timeout=5)
            node.destroy_node()
            rclpy.try_shutdown()


if __name__ == '__main__':
    check()
