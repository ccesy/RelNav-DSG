#!/usr/bin/env python3
"""Replay identical RGB-D exposures to the two policies. No controller, no robot."""
import argparse
import csv
import math
import os
from collections import Counter
from pathlib import Path
import subprocess
import tempfile
import time
from ament_index_python.packages import get_package_prefix
from geometry_msgs.msg import TransformStamped
import rclpy
from rclpy.serialization import deserialize_message
from relnav_msgs.msg import FollowTrajectory
from relnav_msgs.srv import BindFollowTarget
from rosgraph_msgs.msg import Clock
import rosbag2_py as bag
from tf2_ros import StaticTransformBroadcaster
from record_follow_inputs import TOPICS


def paired_input(root):
    reader=bag.SequentialReader()
    reader.open(bag.StorageOptions(uri=str(root),storage_id='sqlite3'),bag.ConverterOptions('',''))
    frame={}
    while reader.has_next():
        topic, raw, ns=reader.read_next()
        frame[topic]=deserialize_message(raw,TOPICS[topic])
        if len(frame)==len(TOPICS):
            assert all(m.header.stamp.sec*10**9+m.header.stamp.nanosec==ns for m in frame.values())
            yield ns,frame
            frame={}


def exercise(args, scene, output):
    node=rclpy.create_node('replay_'+scene.lower())
    children=[]
    both=('wam','modular')
    counts={name:Counter() for name in both}
    stamps={name:set() for name in both}
    clients={}
    publishers={t:node.create_publisher(cls,t,5) for t,cls in TOPICS.items()}
    clock=node.create_publisher(Clock,'/clock',10)
    tf=StaticTransformBroadcaster(node)

    def recv(name,m):
        ns=m.header.stamp.sec*10**9+m.header.stamp.nanosec
        if ns in stamps[name]:
            return
        assert m.session_id==961
        assert len(m.poses_odom)==(0 if m.tracking_state==2 else 7)
        stamps[name].add(ns)
        counts[name][m.tracking_state]+=1
        if m.poses_odom and m.poses_odom[-1].position.x>.05:
            counts[name]['forward']+=1

    def wait(seconds,check):
        end=time.monotonic()+seconds
        while not check() and time.monotonic()<end:
            rclpy.spin_once(node,timeout_sec=.002)
        return check()

    with tempfile.TemporaryDirectory() as tmp:
        try:
            for name in both:
                topic='/comparison/'+name
                clients[name]=node.create_client(BindFollowTarget,topic+'/bind')
                node.create_subscription(FollowTrajectory,topic+'/poses',lambda m,key=name:recv(key,m),10)
                children.append(subprocess.Popen([str(Path(get_package_prefix('relnav_trackwam'))/
                    'lib/relnav_trackwam/trackwam_follow_node'),'--ros-args','-r','__node:='+name,
                    '-r','/relnav/bind_follow_target:='+topic+'/bind','-r','/relnav/unbind_follow_target:='+topic+'/unbind',
                    '-r','/relnav/follow_trajectory:='+topic+'/poses','-r','/relnav/goal_constraint:='+topic+'/goal',
                    '-p','use_sim_time:=true','-p','follow_backend:='+name,'-p','camera_info_topic:=/go2/camera/color/camera_info',
                    '-p','follow_evidence_dir:='+tmp+'/'+name,'-p','dino_engine_path:='+str(args.models/'dinov2.engine'),
                    '-p','trackwam_engine_path:='+str(args.models/'trackwam.engine')]))
            assert wait(20,lambda:all(c.service_is_ready() for c in clients.values()) and
                        min(p.get_subscription_count() for p in publishers.values())>=2)
            # Fixed camera extrinsics and stationary base. Only benchmark the
            # identity, depth and reference outputs, never closed-loop motion.
            base,cam=TransformStamped(),TransformStamped()
            base.header.frame_id,base.child_frame_id='odom','base_link'
            base.transform.rotation.w=1.
            cam.header.frame_id,cam.child_frame_id='base_link','camera_color_optical_frame'
            q=cam.transform.rotation
            s,c=math.sin(math.pi/24),math.cos(math.pi/24)
            q.x,q.y,q.z,q.w=(-c-s)/2,(c+s)/2,(s-c)/2,(c-s)/2
            cam.transform.translation.x,cam.transform.translation.z=.342455,.050859
            tf.sendTransform([base,cam])
            wait(.6,lambda:False)
            bound=False
            n=multi=0
            for ns,frame in paired_input(args.root/scene):
                if ns<2.e9:
                    continue
                boxes=frame['/perception/person_boxes']
                msg=Clock(clock=boxes.header.stamp)
                # Deliver the camera, depth and detections before each new exposure.
                for topic in list(TOPICS)[::-1]:
                    publishers[topic].publish(frame[topic])
                clock.publish(msg)
                if bound:
                    n+=1
                    multi+=int(len(boxes.points)>1)
                    wait(.15,lambda:all(ns in stamps[name] for name in both))
                    continue
                wait(.04,lambda:False)
                central=[]
                for i,p in enumerate(boxes.points):
                    w,h=(channel.values[i] for channel in boxes.channels[:2])
                    if abs(p.x+w*.5-424)<120 and h>150:
                        central.append([int(p.x),int(p.y),int(p.x+w),int(p.y+h)])
                if len(central)!=1:
                    continue
                req=BindFollowTarget.Request(session_id=961,bbox_xyxy=central[0])
                futures=[client.call_async(req) for client in clients.values()]
                assert wait(5,lambda:all(f.done() for f in futures))
                for f in futures:
                    assert f.result().success, f.result().message
                bound=True
            assert bound and n>0
            for name,counter in counts.items():
                row=[scene,name,n,multi,*[counter[k] for k in (0,1,2,'forward')],n-len(stamps[name])]
                print(row,flush=True)
                output.writerow(row)
        finally:
            for child in children:
                child.terminate()
            for child in children:
                child.wait(timeout=10)
            node.destroy_node()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--models',type=Path,default=Path.home()/'.cache/relnav-dsg')
    parser.add_argument('--cases',nargs='+',default=['EXIT','DT','BFT_L','BFT_R','STT'])
    args=parser.parse_args()
    if os.getenv('ROS_LOCALHOST_ONLY')!='1' or os.getenv('ROS_DOMAIN_ID')!='155':
        parser.error('Simulation only, set localhost domain 155')
    rclpy.init()
    with args.output.open('w') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(['scene','backend','frames','multiple_boxes','stable','predict','halt','forward_gt_5cm','missing'])
        for scene in args.cases:
            exercise(args,scene,writer)
            stream.flush()
    rclpy.try_shutdown()
