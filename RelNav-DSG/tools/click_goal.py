#!/usr/bin/python3
"""Forward the latest RViz goal to Nav2 and relay the Hydra grid for display."""
import math

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import Bool
from std_srvs.srv import Trigger
from tf2_geometry_msgs import do_transform_pose
from tf2_ros import Buffer, TransformException, TransformListener


class ClickGoal(Node):
    def __init__(self):
        super().__init__('relnav_click_goal')
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.nav = ActionClient(self, NavigateToPose, '/navigate_to_pose')
        self.have_grid = False
        self.degraded = False
        self.active = self.queued = None
        self.cancel_requested = False
        self.pending = False
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.grid_pub = self.create_publisher(OccupancyGrid, '/relnav/free_space', qos)
        self.create_subscription(OccupancyGrid, '/hydra/gvd/occupancy', self.update, qos)
        self.create_subscription(Bool, '/relnav/localization_degraded', self.localization, qos)
        self.create_subscription(PoseStamped, '/goal_pose', self.click, 1)
        self.create_service(Trigger, '/relnav/cancel_click', self.cancel)

    def update(self, msg):
        if not self.have_grid:
            self.get_logger().info('Hydra 栅格已到达，使用 RViz 2D Goal Pose 选点')
        # The pinned Hydra GVD sink labels the local voxel slice "map", but
        # integrates with odom_T_body. Keep it in odom across loop corrections.
        if msg.header.frame_id not in ('map', 'odom'):
            return
        msg.header.frame_id = 'odom'
        self.have_grid = True
        self.grid_pub.publish(msg)

    def localization(self, msg):
        self.degraded = msg.data
        if self.degraded:
            self.queued = None
            if self.pending or self.active:
                self.stop_current()

    def click(self, msg):
        warn = self.get_logger().warning
        if self.degraded:
            return warn('定位已退化，暂停接受导航目标')
        if not self.nav.server_is_ready():
            return warn('Nav2 尚未就绪，请等待启动完成后重新选点')
        p, q = msg.pose.position, msg.pose.orientation
        if not msg.header.frame_id or not all(math.isfinite(x) for x in (p.x, p.y, p.z)):
            return warn('目标坐标或坐标系无效')
        if not math.isclose(math.hypot(q.x, q.y, q.z, q.w), 1.0, abs_tol=1e-3):
            return warn('目标朝向无效')
        try:
            if msg.header.frame_id != 'odom':
                tf = self.tf.lookup_transform('odom', msg.header.frame_id, Time())
                msg.pose = do_transform_pose(msg.pose, tf)
        except TransformException as exc:
            return warn(str(exc))
        msg.pose.position.z = 0.0
        msg.header.frame_id = 'odom'

        # One slot coalesces repeated clicks, including clicks before Nav2
        # acknowledges the first request. Wait for its terminal result so a
        # late cancel cannot interrupt the replacement.
        self.queued = msg
        if self.pending or self.active:
            self.get_logger().info('收到新目标，正在替换上一个目标')
            self.stop_current()
        else:
            self.dispatch()

    def dispatch(self):
        self.cancel_requested = False
        if self.queued is None:
            return
        msg, self.queued = self.queued, None
        p = msg.pose.position
        msg.header.stamp = self.get_clock().now().to_msg()
        self.pending = True
        self.get_logger().info(f'发送 Nav2 目标 odom ({p.x:.2f}, {p.y:.2f})')
        self.nav.send_goal_async(NavigateToPose.Goal(pose=msg)).add_done_callback(self.accepted)

    def accepted(self, future):
        self.pending = False
        if future.exception():
            self.get_logger().error(str(future.exception()))
            return self.dispatch()
        handle = future.result()
        if not handle.accepted:
            self.get_logger().warning('Nav2 拒绝目标，请检查生命周期状态')
            return self.dispatch()
        self.active = handle
        handle.get_result_async().add_done_callback(self.done)
        if self.cancel_requested:
            self.cancel_requested = False
            self.stop_current()

    def stop_current(self):
        if self.cancel_requested:
            return
        self.cancel_requested = True
        if self.active:
            handle = self.active
            handle.cancel_goal_async().add_done_callback(
                lambda future: self.cancel_response(handle, future))

    def cancel_response(self, handle, future):
        if self.active is not handle:
            return
        if future.exception() or not future.result().goals_canceling:
            self.cancel_requested = False
            self.get_logger().warning('Nav2 未确认取消，等待当前任务结束或重试取消')

    def done(self, future):
        self.active = None
        if future.exception():
            self.get_logger().error(str(future.exception()))
        else:
            status = future.result().status
            self.get_logger().info({GoalStatus.STATUS_SUCCEEDED: '已到达',
                                    GoalStatus.STATUS_CANCELED: '已取消'}.get(status, '导航失败，请查看 Nav2 日志'))
        self.dispatch()

    def cancel(self, request, response):
        self.queued = None
        response.success = self.pending or self.active is not None
        if response.success:
            self.stop_current()
        response.message = '已请求取消' if response.success else '没有正在执行的点击目标'
        return response


if __name__ == '__main__':
    rclpy.init()
    node = ClickGoal()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
