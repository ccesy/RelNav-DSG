#!/usr/bin/env python3
"""Route RViz clicks through the same localization, PCT and MPPI checks as patrol."""
import math
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from relnav_msgs.msg import LocalizationStatus, SemanticGoalConstraint as Goal
from std_srvs.srv import Trigger
from tf2_geometry_msgs import do_transform_pose
from tf2_ros import Buffer, TransformException, TransformListener


class ClickGoal(Node):
    def __init__(self):
        super().__init__('click_goal')
        # RViz's 2D goal lacks a level selector. Use an explicit destination
        # when configured, otherwise bind to the current localization.
        self.floor = self.declare_parameter('target_floor_id', '').value
        self.submap = self.declare_parameter('target_submap_id', '').value
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.status = LocalizationStatus()
        self.goals = self.create_publisher(Goal, '/relnav/goal_constraint', 5)
        self.create_subscription(LocalizationStatus, '/relnav/localization_status',
                                 lambda msg: setattr(self, 'status', msg), 1)
        self.create_subscription(PoseStamped, '/goal_pose', self.on_goal, 1)
        self.create_service(Trigger, '/relnav/cancel_click', self.cancel)

    def goal(self, action):
        t = self.get_clock().now()
        goal = Goal(action_type=action, request_id=t.nanoseconds, session_id=self.status.session_id,
                    map_version=self.status.map_version, floor_id=self.status.floor_id)
        goal.header.frame_id = 'map'
        goal.header.stamp = t.to_msg()
        return goal

    def on_goal(self, msg):
        age = (self.get_clock().now() - rclpy.time.Time.from_msg(self.status.header.stamp)).nanoseconds
        p, q = msg.pose.position, msg.pose.orientation
        if (not self.status.valid or not 0 <= age <= 500000000 or not msg.header.frame_id
                or not all(map(math.isfinite, (p.x, p.y, p.z)))
                or not math.isclose(math.hypot(q.x, q.y, q.z, q.w), 1., abs_tol=.001)):
            self.get_logger().warn('Rejected invalid click or expired localization')
            return
        goal = self.goal(Goal.ACTION_GOTO_PLACE)
        try:
            if msg.header.frame_id != 'map':
                tf = self.tf.lookup_transform('map', msg.header.frame_id, rclpy.time.Time())
                msg.pose = do_transform_pose(msg.pose, tf)
        except TransformException as exc:
            self.get_logger().warn(str(exc))
            return
        goal.floor_id = self.floor or self.status.floor_id
        goal.submap_id = self.submap or (self.status.submap_id if goal.floor_id == self.status.floor_id
                                         else goal.floor_id)
        goal.goal_pose_map = msg.pose
        self.goals.publish(goal)

    def cancel(self, _, response):
        self.goals.publish(self.goal(Goal.ACTION_STOP))
        response.success, response.message = True, 'Stop requested'
        return response


if __name__ == '__main__':
    rclpy.init()
    node = ClickGoal()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
