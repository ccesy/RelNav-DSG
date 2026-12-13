"""Offline tests, no ROS graph, controller or simulator needed."""
from concurrent.futures import Future
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from click_goal import ClickGoal, GoalStatus, PoseStamped, Trigger, Time


def goal(x):
    msg = PoseStamped()
    msg.header.frame_id = 'odom'
    msg.pose.position.x = float(x)
    msg.pose.orientation.w = 1.0
    return msg


class ClickTest(unittest.TestCase):
    def setUp(self):
        # Bypass ROS node initialization. Calls use only local futures.
        n = self.node = ClickGoal.__new__(ClickGoal)
        n.get_logger = Mock()
        n.get_clock = Mock()
        n.get_clock.return_value.now.return_value = Time()
        n.nav = Mock()
        n.nav.send_goal_async.side_effect = self.send
        n.queued = n.active = None
        n.pending = n.cancel_requested = False
        self.sent = []
        self.replies = []

    def send(self, request):
        self.sent.append(request.pose.pose.position.x)
        reply = Future()
        self.replies.append(reply)
        return reply

    def accept(self):
        handle = Mock(accepted=True)
        handle.get_result_async.return_value = Future()
        handle.cancel_goal_async.return_value = Future()
        self.replies[-1].set_result(handle)
        return handle

    def test_no_grid_or_distance_gate(self):
        self.node.click(goal(25))
        self.assertEqual(self.sent, [25])

    def test_latest_click_across_ack_and_cancel(self):
        self.node.click(goal(1))
        self.node.click(goal(2))
        old = self.accept()
        self.node.click(goal(3))
        old.cancel_goal_async.assert_called_once()
        self.assertEqual(self.sent, [1])
        old.get_result_async().set_result(SimpleNamespace(status=GoalStatus.STATUS_CANCELED))
        self.assertEqual(self.sent, [1, 3])
        current = self.accept()
        self.node.cancel(None, Trigger.Response())
        old.cancel_goal_async().set_result(SimpleNamespace(goals_canceling=[]))
        self.assertIs(self.node.active, current)
        self.assertTrue(self.node.cancel_requested)

    def test_cancel_clears_pending_replacement(self):
        self.node.click(goal(1))
        self.node.click(goal(2))
        self.assertTrue(self.node.cancel(None, Trigger.Response()).success)
        handle = self.accept()
        handle.cancel_goal_async.assert_called_once()
        handle.get_result_async().set_result(SimpleNamespace(status=GoalStatus.STATUS_CANCELED))
        self.assertEqual(self.sent, [1])
        self.assertFalse(self.node.cancel(None, Trigger.Response()).success)

    def test_rejection_still_dispatches_latest(self):
        self.node.click(goal(1))
        self.node.click(goal(2))
        self.replies[0].set_result(SimpleNamespace(accepted=False))
        self.assertEqual(self.sent, [1, 2])

    def test_invalid_click_does_not_stop_active_navigation(self):
        self.node.click(goal(1))
        old = self.accept()
        self.node.click(goal(float('nan')))
        invalid = goal(2)
        invalid.pose.orientation.w = 0.0
        self.node.click(invalid)
        old.cancel_goal_async.assert_not_called()
        self.node.click(goal(3))
        old.cancel_goal_async.assert_called_once()
        old.get_result_async().set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED))
        self.assertEqual(self.sent, [1, 3])


if __name__ == '__main__':
    unittest.main()
