#!/usr/bin/env python3
"""Isolated ROS 2 wiring smoke test with injected detections and real GPU engines."""
import argparse
import math
import hashlib
import json
import os
from pathlib import Path
import time

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import Point32, TransformStamped
import numpy as np
import rclpy
from relnav_msgs.msg import FollowTrajectory, SemanticGoalConstraint
from relnav_msgs.srv import BindFollowTarget, FollowEvent
from sensor_msgs.msg import CameraInfo, ChannelFloat32, Image, PointCloud
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--modular", action="store_true",
                        help="Check missing depth before and after modular track initialization")
    args = parser.parse_args()
    if os.getenv("ROS_LOCALHOST_ONLY") != "1" or os.getenv("ROS_DOMAIN_ID") != "173":
        parser.error("Run only on localhost in isolated ROS_DOMAIN_ID=173")
    rclpy.init()
    node = rclpy.create_node("follow_session_test")
    # Use only on a private test ROS_DOMAIN_ID with an isolated follow component.
    client = node.create_client(BindFollowTarget, "/relnav/bind_follow_target")
    release = node.create_client(Trigger, "/relnav/unbind_follow_target")
    session=time.time_ns()
    def call(name, label=None, success=True):
        kind=FollowEvent if label is not None else Trigger
        op=node.create_client(kind,"/trackwam_follow_node/"+name)
        assert op.wait_for_service(timeout_sec=2.)
        request=kind.Request()
        if label is not None:
            request.label=label
        reply=op.call_async(request)
        rclpy.spin_until_future_complete(node,reply,timeout_sec=2.)
        assert reply.result().success==success,reply.result().message
        return reply.result().message

    depths = node.create_publisher(Image,"/perception/synced_depth",2)
    rgb = node.create_publisher(Image, "/perception/synced_rgb", 2)
    masks = node.create_publisher(Image, "/perception/dynamic_person_mask", 2)
    boxes = node.create_publisher(PointCloud, "/perception/person_boxes", 2)
    info = node.create_publisher(CameraInfo, "/camera/color/camera_info", 2)
    paths, goals = [], []
    node.create_subscription(FollowTrajectory, "/relnav/follow_trajectory", paths.append, 5)
    node.create_subscription(SemanticGoalConstraint, "/relnav/goal_constraint", goals.append, 5)
    assert client.wait_for_service(timeout_sec=15)
    tf = StaticTransformBroadcaster(node)
    base, camera = TransformStamped(), TransformStamped()
    base.header.frame_id, base.child_frame_id = "odom", "base_link"
    base.transform.rotation.w = 1.
    camera.header.frame_id, camera.child_frame_id = "base_link", "cam"
    q = camera.transform.rotation
    q.x, q.y, q.z, q.w = -.5, .5, -.5, .5
    tf.sendTransform([base, camera])
    cv2.setNumThreads(1)
    cv = CvBridge()
    frame = cv2.resize(cv2.imread(str(args.image)), (848, 480))
    image = cv.cv2_to_imgmsg(frame, encoding="bgr8")
    k = CameraInfo(width=848, height=480, k=[442., 0., 424., 0., 442., 240., 0., 0., 1.])

    def play(seconds, people, measured_depth=2., *, single=False):
        if single:
            # Avoid dropping the isolated exposure between the 15 Hz prediction ticks.
            time.sleep(.075)
        start = time.monotonic()
        i = 0
        while time.monotonic() - start < seconds:
            i += 1
            exposure = node.get_clock().now().to_msg()
            image.header.frame_id, image.header.stamp = "cam", exposure
            k.header = image.header
            info.publish(k)
            cloud = PointCloud(header=image.header)
            # Full-frame synthetic detection isolates the identity/state pipeline
            # from YOLO recall. Two coincident boxes force an identity conflict.
            cloud.points = [Point32()] * people
            cloud.channels = [ChannelFloat32(name="width", values=[848.] * people),
                              ChannelFloat32(name="height", values=[480.] * people)]
            boxes.publish(cloud)
            mask = cv.cv2_to_imgmsg(np.full((480, 848), 255 if people else 0, np.uint8), "mono8")
            mask.header = image.header
            masks.publish(mask)
            depth=cv.cv2_to_imgmsg(np.full((480,848),measured_depth,np.float32),"32FC1")
            depth.header=image.header
            depths.publish(depth)
            rgb.publish(image)
            end = start + (seconds if single else i / 30.)
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=.005)
            if single:
                break
        assert all(len(p.poses_odom) == (0 if p.tracking_state == 2 else 7) for p in paths)
        if paths:
            p = paths[-1]
            print(len(paths), p.tracking_state, p.identity_confidence, p.est_target_range_m)
            assert math.isfinite(p.identity_confidence) and p.session_id == session
        return exposure

    play(.55, 1)
    req = BindFollowTarget.Request(session_id=session, bbox_xyxy=[0, 0, 848, 480])
    future = client.call_async(req)
    rclpy.spin_until_future_complete(node, future, timeout_sec=2)
    assert future.result().success, future.result().message
    if args.modular:
        play(.6, 1, 0.)
        assert paths and not any(p.poses_odom for p in paths)
    play(1., 1)
    assert goals and goals[-1].action_type == SemanticGoalConstraint.ACTION_FOLLOW_TARGET
    assert paths[-1].tracking_state == FollowTrajectory.STATE_STABLE
    # The synthetic camera is horizontal with no lever arm. The current
    # target range should equal the injected median, not a future anchor.
    assert abs(paths[-1].est_target_range_m-2.)<.03
    if args.modular:
        # A single depth hole keeps RGB identity. Check the exact exposure so
        # a delayed stable trajectory cannot accidentally satisfy the test.
        before = len(paths)
        hole = play(.10, 1, 0., single=True)
        play(.4, 1)
        observed = [p for p in paths[before:] if p.header.stamp == hole]
        assert len(observed) == 1
        predicted = observed[0]
        assert predicted.tracking_state == FollowTrajectory.STATE_OCCLUDED_PREDICTING
        assert predicted.identity_confidence >= .65
        end = predicted.poses_odom[-1].position
        assert 0. < math.hypot(end.x, end.y) <= .35 * .7 + 1.e-5
        assert all(p.tracking_state != FollowTrajectory.STATE_LOST_HALT for p in paths[before:])
        assert paths[-1].tracking_state == FollowTrajectory.STATE_STABLE

        # Fresh RGB alone must not refresh the 1.5 s depth deadline.
        before = len(paths)
        play(1.1, 1, 0.)
        assert paths[-1].tracking_state == FollowTrajectory.STATE_OCCLUDED_PREDICTING
        assert all(p.tracking_state != FollowTrajectory.STATE_LOST_HALT for p in paths[before:])
        play(.65, 1, 0.)
        assert paths[-1].tracking_state == FollowTrajectory.STATE_LOST_HALT
        play(.8, 1)
        assert paths[-1].tracking_state == FollowTrajectory.STATE_STABLE
    else:
        # One isolated median jump and the return to the original range
        # should both rebase WAM velocity without breaking the active path.
        before = len(paths)
        jump = play(.10, 1, 3., single=True)
        play(.4, 1)
        observed = [p for p in paths[before:] if p.header.stamp == jump]
        assert len(observed) == 1 and abs(observed[0].est_target_range_m-3.) < .03
        assert all(p.tracking_state == FollowTrajectory.STATE_STABLE for p in paths[before:])
        assert abs(paths[-1].est_target_range_m-2.) < .03
    event=Path(call("mark_follow_event","test-event"))
    assert json.loads(event.read_text())["label"]=="test-event"
    play(.2,1)
    photo=Path(call("capture_follow_photo"))
    meta=json.loads(photo.read_text())
    assert meta["session_id"]==session and meta["map"] is None and meta["odom"]["xyz_m"]==[0.,0.,0.]
    assert "odom_tf_stamp_ns" in meta
    assert not list(photo.parent.glob("*.tmp.*"))
    assert hashlib.sha256((photo.parent/meta["photo"]).read_bytes()).hexdigest()==meta["sha256"]
    call("pause_follow")
    play(.3,1)
    assert paths[-1].tracking_state==FollowTrajectory.STATE_LOST_HALT
    call("capture_follow_photo",success=False)
    call("resume_follow")
    play(.8,1)
    assert paths[-1].tracking_state==FollowTrajectory.STATE_STABLE
    play(.6, 0)
    assert paths[-1].tracking_state == FollowTrajectory.STATE_OCCLUDED_PREDICTING
    play(2.8, 0)
    assert paths[-1].tracking_state == FollowTrajectory.STATE_LOST_HALT
    play(.8, 1)
    assert paths[-1].tracking_state == FollowTrajectory.STATE_STABLE
    play(.4, 2)
    assert paths[-1].tracking_state == FollowTrajectory.STATE_LOST_HALT
    future = release.call_async(Trigger.Request())
    rclpy.spin_until_future_complete(node, future, timeout_sec=1)
    assert future.result().success
    summary=json.loads((photo.parent/"summary.json").read_text())
    assert summary["events"]==[event.name,photo.name]
    # Explicit scan plus a near-field tag in a single person box.
    frame[160:280,360:480]=255
    tag=cv2.aruco.drawMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),42,100)
    frame[170:270,370:470]=cv2.cvtColor(tag,cv2.COLOR_GRAY2BGR)
    image=cv.cv2_to_imgmsg(frame,encoding="bgr8")
    paths.clear()
    session+=1
    play(.3,1)
    ticket=dict(session_id=session,subject="test-operator",tag_id=42)
    call("bind_follow_scan",json.dumps(dict(ticket,tag_id=41)),success=False)
    play(.3,1)
    call("bind_follow_scan",json.dumps(ticket))
    play(.9,1)
    assert paths[-1].tracking_state==FollowTrajectory.STATE_STABLE
    tagged=json.loads(Path(call("capture_follow_photo")).read_text())
    assert tagged["subject"]==ticket["subject"] and tagged["session_id"]==session
    f=release.call_async(Trigger.Request())
    rclpy.spin_until_future_complete(node,f,timeout_sec=2.)
    assert f.result().success
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
