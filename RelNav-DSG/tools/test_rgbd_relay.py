"""Isolated ROS test of the 8 ms RGB-D relay with an unavailable segmenter."""
import os
from pathlib import Path
import subprocess
import time

from ament_index_python.packages import get_package_prefix
import rclpy
from sensor_msgs.msg import Image


def test_relay():
    assert os.getenv('ROS_LOCALHOST_ONLY') == '1' and os.getenv('ROS_DOMAIN_ID') == '175'
    os.environ.setdefault('FASTRTPS_DEFAULT_PROFILES_FILE', str(
        Path(get_package_prefix('relnav_bringup'))/'share/relnav_bringup/config/fastdds_image_transport.xml'))
    rclpy.init()
    node = rclpy.create_node('test_rgbd_relay')
    prefix = Path(get_package_prefix('trt_semseg_ros'))/'lib/trt_semseg_ros'
    relay = subprocess.Popen([prefix/'rgbd_sync_relay_node'])
    failed = subprocess.Popen([prefix/'trt_seg_node', '--ros-args', '-p', 'engine_path:=/missing.engine'])
    try:
        rgb = node.create_publisher(Image, '/camera/color/image_raw', 5)
        depth = node.create_publisher(Image, '/camera/aligned_depth_to_color/image_raw', 5)
        received = {'rgb': [], 'depth': []}
        for key in received:
            node.create_subscription(Image, '/perception/synced_'+key,
                                     lambda m, key=key: received[key].append(m.header.stamp), 5)

        def spin(seconds):
            deadline = time.monotonic()+seconds
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.002)
        spin(1.)
        assert rgb.get_subscription_count() and depth.get_subscription_count()
        assert failed.poll() is None
        expected = []
        for i in range(33):
            # Invalid 9 ms pair sandwiched between 7 ms pairs, plus an exact
            # final pair to flush the ApproximateTime queue.
            t = 1000000000 + i*33333333
            delay = 9000000 if i == 15 else (0 if i == 32 else 7000000)
            for pub, encoding, n, stamp in [(rgb,'rgb8',3,t), (depth,'16UC1',2,t+delay)]:
                msg = Image(encoding=encoding, width=848, height=480, step=848*n)
                msg.header.stamp = rclpy.time.Time(nanoseconds=stamp).to_msg()
                msg.data.frombytes(bytes(848*480*n))
                pub.publish(msg)
            if delay <= 8000000:
                expected.append(rclpy.time.Time(nanoseconds=t).to_msg())
            spin(.033)
        spin(.4)
        assert received['rgb'] == expected and received['depth'] == expected, (
            len(received['rgb']), len(received['depth']), len(expected))
        print('matched', len(expected), 'pairs, 9 ms pair excluded, identical RGB-D stamps')
    finally:
        for child in (relay, failed):
            child.terminate()
            child.wait(timeout=5)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    test_relay()
