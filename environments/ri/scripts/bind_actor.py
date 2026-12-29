"""对 Gazebo 中唯一可见的近距离行人申请正式绑定，并按需录制演示照片。"""
import json
import os
import time
import rclpy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud
from relnav_msgs.srv import FollowEvent
from rosgraph_msgs.msg import Clock
from std_srvs.srv import Trigger


def main():
    if os.environ.get('ROS_LOCALHOST_ONLY')!='1':
        raise RuntimeError('Local RI simulation only')
    rclpy.init()
    node=rclpy.create_node('ri_demo_bind')
    bind=node.create_client(FollowEvent,'/trackwam_follow_node/bind_follow_scan')
    photo=node.create_client(Trigger,'/trackwam_follow_node/capture_follow_photo')
    release=node.create_client(Trigger,'/relnav/unbind_follow_target')
    now=0.
    people=0
    simulation=False

    def clock(msg):
        nonlocal now
        now=msg.clock.sec+msg.clock.nanosec*1.e-9

    def boxes(msg):
        nonlocal people
        people=len(msg.points)

    def odom(msg):
        nonlocal simulation
        simulation=True

    def call(client,request):
        future=client.call_async(request)
        rclpy.spin_until_future_complete(node,future,timeout_sec=4.)
        if not future.done():
            raise TimeoutError(client.srv_name)
        result=future.result()
        print(f'{now:.2f}',result,flush=True)
        return result.success

    node.create_subscription(Clock,'/clock',clock,1)
    node.create_subscription(Odometry,'/simulation/odom',odom,1)
    node.create_subscription(PointCloud,'/perception/person_boxes',boxes,2)
    ticket=json.dumps(dict(session_id=time.time_ns(),subject='ri_actor'))
    bound=shot=False
    last=0.
    deadline=time.monotonic()+180
    try:
        while time.monotonic()<deadline and now<44:
            rclpy.spin_once(node,timeout_sec=.05)
            if not simulation or now<9 or now-last<.5:
                continue
            if not bound and people==1 and bind.service_is_ready() and 'ri_bridge' in node.get_node_names():
                last=now
                bound=call(bind,FollowEvent.Request(label=ticket))
                start=now
            if bound and not shot and now-start>=2:
                last=now
                shot=call(photo,Trigger.Request())
        if not bound or not shot:
            raise RuntimeError('No unique binding or no qualified photo during the demo')
    finally:
        if bound and release.service_is_ready():
            call(release,Trigger.Request())
        node.destroy_node()
        rclpy.try_shutdown()


if __name__=='__main__':
    main()
