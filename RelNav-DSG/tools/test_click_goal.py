"""Exercise the active RViz entry point without publishing to a robot."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock
from rclpy.time import Time
from rclpy.clock import ClockType
from geometry_msgs.msg import PoseStamped
from relnav_msgs.msg import LocalizationStatus, SemanticGoalConstraint
from std_srvs.srv import Trigger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/relnav_bringup/scripts'))
from click_goal import ClickGoal


class ClickTest(unittest.TestCase):
    def setUp(self):
        n = self.node = ClickGoal.__new__(ClickGoal)
        n.get_clock = Mock()
        n.get_logger = Mock()
        t = Time(seconds=3, clock_type=ClockType.ROS_TIME)
        n.get_clock().now.return_value = t
        n.status = LocalizationStatus(valid=True, session_id=19, floor_id='F1', submap_id='F1a')
        n.status.header.stamp = t.to_msg()
        n.goals = Mock()
        n.floor = n.submap = ''
        self.click = PoseStamped()
        self.click.header.frame_id = 'map'
        self.click.pose.orientation.w = 1.

    def test_locked(self):
        self.node.on_goal(self.click)
        g = self.node.goals.publish.call_args.args[0]
        self.assertEqual((g.floor_id, g.submap_id, g.session_id), ('F1', 'F1a', 19))

    def test_remote(self):
        self.node.floor = 'F2'
        self.click.pose.position.z = 3.
        self.node.on_goal(self.click)
        g = self.node.goals.publish.call_args.args[0]
        self.assertEqual((g.floor_id, g.submap_id, g.goal_pose_map.position.z), ('F2', 'F2', 3.))
        self.assertFalse(g.allow_stair_traversal)

    def test_stale(self):
        self.node.status.header.stamp.sec = 1
        self.node.on_goal(self.click)
        self.node.goals.publish.assert_not_called()

    def test_invalid(self):
        self.click.pose.position.z = float('nan')
        self.node.on_goal(self.click)
        self.node.goals.publish.assert_not_called()

    def test_cancel(self):
        self.node.cancel(None, Trigger.Response())
        self.assertEqual(self.node.goals.publish.call_args.args[0].action_type, SemanticGoalConstraint.ACTION_STOP)


if __name__ == '__main__':
    unittest.main()
