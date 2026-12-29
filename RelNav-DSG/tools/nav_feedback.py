"""Read-only ROS monitor for RelNav segmentation, decisions and execution."""
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from relnav_msgs.msg import ExecutionStatus, SemanticGoalConstraint
from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data
from pathlib import Path
import numpy as np
import yaml


def main():
    rclpy.init()
    node = rclpy.create_node('relnav_feedback')
    actions = ('前往目标', '探索', '停止', '需要澄清', '微动消歧', '指定人员跟随')
    states = ('空闲', '执行中', '已到达子目标', '已到达目标', '路线受阻', '故障',
              '等待控制器', '已接受', '已拒绝', '撤销中', '已撤销', '超时', '定位失效', '地形危险')

    def log(text):
        print(time.strftime('%H:%M:%S'), text, flush=True)

    def goal(msg):
        action = actions[msg.action_type] if msg.action_type < len(actions) else msg.action_type
        log(f'[{msg.session_id}/{msg.map_version}] #{msg.request_id} {action}  {msg.reason_summary}')

    def status(msg):
        state = states[msg.status] if msg.status < len(states) else msg.status
        log(f'[{msg.session_id}/{msg.map_version}] #{msg.request_id} {state}  {msg.detail}')

    # Volatile subscriptions avoid displaying a previous command as a fresh result.
    config = Path(__file__).resolve().parents[1] / 'src/trt_semseg_ros/config/label_space.yaml'
    labels = {entry['semantic_label_id']: entry['name']
              for entry in yaml.safe_load(config.read_text())['labels']}
    previous = None

    def image(msg):
        nonlocal previous
        if msg.encoding not in ('mono16', '16UC1'):
            return
        pixels = np.ndarray((msg.height, msg.width), dtype='>u2' if msg.is_bigendian else '<u2',
                            buffer=msg.data, strides=(msg.step, 2))
        visible = tuple(labels.get(int(i), str(i)) for i in np.unique(pixels) if i)
        if visible != previous:
            log('当前图像分割（不代表已入图）  ' + (', '.join(visible) or '仅背景'))
            previous = visible

    # Do not count as a command receiver for ros2 topic pub --once.
    node.create_subscription(Image, '/semantic/label_image', image, qos_profile_sensor_data)
    node.create_subscription(SemanticGoalConstraint, '/relnav/goal_constraint', goal, 5)
    node.create_subscription(ExecutionStatus, '/relnav/execution_status', status, 10)
    log('正在监听图像分割、语义目标和执行状态。按 Ctrl+C 退出监听。')
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
