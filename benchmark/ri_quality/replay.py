"""独立域回放，前端仅用左右目，真值文件不会进入建图进程。"""
import argparse
from array import array
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import numpy as np
from scipy.spatial.transform import Rotation
import rclpy
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from tf2_ros import StaticTransformBroadcaster
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import CameraInfo, Image
from nav_msgs.msg import Odometry
from pose_graph_tools_msgs.msg import PoseGraph, PoseGraphEdge
from relnav_msgs.msg import LocalizationStatus
from rosgraph_msgs.msg import Clock
from std_srvs.srv import Trigger

HERE=Path(__file__).resolve().parent
NAV=HERE.parents[1]/'RelNav-DSG'


def seconds(stamp):
    return stamp.sec+stamp.nanosec*1e-9


def row(stamp,p):
    q=p.orientation
    return [seconds(stamp),p.position.x,p.position.y,p.position.z,q.x,q.y,q.z,q.w]


def replay(root,seq,out,process,rate):
    source=root/'data'/seq
    times=np.loadtxt(source/'frames.txt')
    meta=json.loads((source/'run.json').read_text())
    intrinsics=meta['capture']['calibration']['rgb']
    w,h=intrinsics['resolution']
    node=rclpy.create_node('ri_quality_replay')
    if node.count_publishers('/clock'):
        raise RuntimeError('Occupied simulation domain')
    camera='/go2/camera/'
    info_pub=node.create_publisher(CameraInfo,camera+'color/camera_info',5)
    info=CameraInfo(height=h,width=w,distortion_model='plumb_bob',k=intrinsics['k'],d=[0.]*5)
    info.p=np.column_stack((np.reshape(info.k,(3,3)),np.zeros(3))).flatten().tolist()
    info.r=np.eye(3).flatten().tolist()
    info.header.frame_id='camera_color_optical_frame'
    clock=node.create_publisher(Clock,'/clock',10)
    tf=StaticTransformBroadcaster(node)
    T=np.loadtxt(root/'extrinsics.txt')
    fixed=TransformStamped(child_frame_id=info.header.frame_id)
    fixed.header.frame_id='base_link'
    p,q=fixed.transform.translation,fixed.transform.rotation
    p.x,p.y,p.z=T[:3,3].tolist()
    q.x,q.y,q.z,q.w=Rotation.from_matrix(T[:3,:3]).as_quat().tolist()
    tf.sendTransform(fixed)
    streams=[]
    for name,topic,encoding,size,frame in (
        ('left','infra1/image_raw','mono8',1,'camera_infra1_optical_frame'),
        ('right','infra2/image_raw','mono8',1,'camera_infra2_optical_frame'),
        ('rgb','color/image_raw','rgb8',3,info.header.frame_id),
        ('depth','depth/image_rect_raw','32FC1',4,info.header.frame_id)):
        pub=node.create_publisher(Image,camera+topic,5)
        data=np.memmap(source/(name+'.bin'),dtype=np.uint8,mode='r').reshape(len(times),w*h*size)
        image=Image(width=w,height=h,encoding=encoding,step=w*size)
        image.header.frame_id=frame
        streams.append((pub,data,image))
    odom,graphs,labels,states,raw=[],[],[],[],[]
    def graph(m):
        graphs[:]=[m]
    node.create_subscription(Odometry,'/relnav/odom_base',lambda m:odom.append(row(m.header.stamp,m.pose.pose)),100)
    node.create_subscription(PoseGraph,'/hydra/backend/pose_graph',graph,10)
    node.create_subscription(PoseGraph,'/relnav/pgo/pose_graph_raw',lambda m:raw.append(row(m.nodes[-1].header.stamp,m.nodes[-1].pose)),100)
    node.create_subscription(Image,'/semantic/label_image',lambda m:labels.append(1),5,raw=True)
    node.create_subscription(LocalizationStatus,'/relnav/localization_status',lambda m:states.append(m.state),50)
    rebuild=node.create_client(Trigger,'/relnav/rebuild_global_map')
    save=node.create_client(Trigger,'/relnav/publish_map_package')
    def spin(deadline):
        while time.monotonic()<deadline:
            rclpy.spin_once(node,timeout_sec=max(0.,deadline-time.monotonic()))
            if process.poll() is not None:
                raise RuntimeError('Launch exited')
    started=time.monotonic()
    while not (rebuild.service_is_ready() and save.service_is_ready() and
               node.count_subscribers('/relnav/online/label_image') and
               node.count_subscribers('/perception/synced_rgb')>=2 and
               node.count_publishers('/relnav/odom_base') and
               all(pub.get_subscription_count() for pub,_,_ in streams)):
        if time.monotonic()-started>75:
            raise TimeoutError('ROS graph setup failed')
        info_pub.publish(info)
        spin(time.monotonic()+.1)
    spin(time.monotonic()+.4)
    start=time.monotonic()
    print(seq,'ready',flush=True)
    for i,t in enumerate(times):
        spin(start+(t-times[0])/rate)
        stamp=Time(nanoseconds=round(t*1e9)).to_msg()
        clock.publish(Clock(clock=stamp))
        info.header.stamp=stamp
        info_pub.publish(info)
        for pub,data,image in streams:
            image.header.stamp=stamp
            image.data=array('B',data[i].tobytes())
            pub.publish(image)
        if i%200==0:
            print(seq,'input',i,'odom',len(odom),'keyframes',len(raw),'labels',len(labels),flush=True)
    spin(time.monotonic()+2.)
    np.savetxt(out/'odom.tum',odom,fmt='%.12f')
    np.savetxt(out/'raw.tum',raw,fmt='%.12f')
    if not graphs or not odom:
        raise RuntimeError('Missing odometry or PGO output')
    final=graphs[0]
    poses=[row(n.header.stamp,n.pose) for n in final.nodes]
    np.savetxt(out/'pgo.tum',poses,fmt='%.12f')
    status=dict(scene=seq,input=len(times),tracked=len(odom),labels=len(labels),keyframes=len(poses),
        elapsed=time.monotonic()-start,degraded=states.count(4),rate=rate,
        loops=sum(e.type==PoseGraphEdge.LOOPCLOSE for e in final.edges),
        rejected=sum(e.type==PoseGraphEdge.REJECTED_LOOPCLOSE for e in final.edges))
    for name,client in [('rebuild',rebuild),('publish',save)]:
        future=client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node,future,timeout_sec=180)
        if not future.done():
            raise TimeoutError(name)
        resp=future.result()
        status[name]=dict(success=resp.success,message=resp.message)
        (out/'stats.json').write_text(json.dumps(status,indent=2)+'\n')
        print(seq,status,flush=True)
        if not resp.success:
            break
    node.destroy_node()


def run(root,scene,rate):
    seq=scene+'-1'
    out=root/'output'/seq
    out.mkdir(parents=True,exist_ok=False)
    cmd=['./relnav.sh','full','mode:=mapping','task_mode:=manual','robot:=ri4438',
         'start_simulation:=false','enable_control:=false','use_taskset:=false',
         'ri_camera_pitch_deg:=10','hydra_log_path:='+str(out),'map_package_root:='+str(out/'maps')]
    env=dict(os.environ,ROS_LOG_DIR=str(out/'ros'))
    with (out/'launch.log').open('w') as log:
        proc=subprocess.Popen(cmd,cwd=NAV,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        try:
            rclpy.init(args=[])
            replay(root,seq,out,proc,rate)
        finally:
            rclpy.try_shutdown()
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(90)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
                    raise
    print(seq,'exit',proc.returncode,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--rate',type=float,default=.85)
    cli.add_argument('scenes',nargs='+')
    opts=cli.parse_args()
    if os.environ.get('ROS_LOCALHOST_ONLY')!='1' or os.environ.get('ROS_DOMAIN_ID') not in ('194','195'):
        cli.error('Run with source env.sh in the isolated benchmark domain 194 or 195')
    for s in opts.scenes:
        run(opts.root.resolve(),s,opts.rate)
