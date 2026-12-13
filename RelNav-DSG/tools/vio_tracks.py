#!/usr/bin/python3
"""Read-only RViz tracks for the Go2 OpenVINS and Hydra pose graph."""
from collections import deque
from math import dist

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from pose_graph_tools_msgs.msg import PoseGraph, PoseGraphEdge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import Header
from visualization_msgs.msg import Marker


def loop_marker(header):
    marker = Marker(header=header, ns='accepted_loops', type=Marker.LINE_LIST)
    marker.pose.orientation.w = 1.0
    marker.scale.x = 0.055
    marker.color.r = marker.color.a = 1.0
    marker.action = Marker.DELETE
    return marker


class Tracks(Node):
    def __init__(self):
        super().__init__('relnav_vio_tracks')
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.raw_pub = self.create_publisher(Path, '/relnav/vio_path', qos)
        self.opt_pub = self.create_publisher(Path, '/relnav/optimized_path', qos)
        self.loop_pub = self.create_publisher(Marker, '/relnav/loop_edges', qos)
        self.samples = deque(maxlen=12000)
        self.last_stamp = {}
        self.last_publish = None
        self.loop_count = None
        self.create_subscription(Odometry, '/ov_msckf/odom_base', self.odometry, 5)
        self.create_subscription(PoseGraph, '/hydra/backend/pose_graph', self.graph, 1)

    def check_stamp(self, msg, stream):
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        if stamp < self.last_stamp.get(stream, 0):
            self.get_logger().info('仿真时间回退，清空历史轨迹和回环边')
            self.samples.clear()
            self.last_stamp.clear()
            self.last_publish = self.loop_count = None
            self.raw_pub.publish(Path(header=Header(frame_id='odom')))
            header = Header(frame_id='map')
            self.opt_pub.publish(Path(header=header))
            self.loop_pub.publish(loop_marker(header))
        self.last_stamp[stream] = stamp
        return stamp

    def odometry(self, msg):
        stamp = self.check_stamp(msg, 'odom')
        if self.last_publish is not None and stamp - self.last_publish < 200_000_000:
            return
        self.last_publish = stamp
        pose = msg.pose.pose
        p = pose.position
        if self.samples:
            q = self.samples[-1].pose.position
            if dist((p.x, p.y, p.z), (q.x, q.y, q.z)) >= 0.02:
                self.samples.append(PoseStamped(header=msg.header, pose=pose))
        else:
            self.samples.append(PoseStamped(header=msg.header, pose=pose))
        # Render the whole uncorrected odom track with the current sample’s map->odom TF.
        self.raw_pub.publish(Path(header=msg.header,
                                  poses=list(self.samples)))

    def graph(self, msg):
        self.check_stamp(msg, 'graph')
        nodes = {n.key: n for n in msg.nodes if n.robot_id == 0}
        path = Path(header=msg.header)
        for key in sorted(nodes):
            node = nodes[key]
            header = Header(frame_id=msg.header.frame_id, stamp=node.header.stamp)
            path.poses.append(PoseStamped(header=header, pose=node.pose))
        self.opt_pub.publish(path)

        marker = loop_marker(msg.header)
        for edge in msg.edges:
            if edge.type != PoseGraphEdge.LOOPCLOSE or edge.robot_from or edge.robot_to:
                continue
            a, b = nodes.get(edge.key_from), nodes.get(edge.key_to)
            if a is not None and b is not None:
                marker.points.extend([a.pose.position, b.pose.position])
        if marker.points:
            marker.action = Marker.ADD
        self.loop_pub.publish(marker)
        count = len(marker.points) // 2
        if count != self.loop_count:
            self.get_logger().info(f'Hydra 后端关键帧 {len(nodes)}，当前接受的回环边 {count}')
            self.loop_count = count


if __name__ == '__main__':
    rclpy.init()
    node = Tracks()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
