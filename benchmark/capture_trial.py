"""Go2 ground-truth route driver, only for an isolated run_vio_suite simulation."""
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time
import json
import cv2
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data as qos, QoSProfile, ReliabilityPolicy

case,rep,out=sys.argv[1:]; rep=int(rep);out=Path(out)
if not (os.environ.get('IGN_PARTITION','').startswith('go2_trial_') and
        os.environ.get('ROS_LOCALHOST_ONLY')=='1' and int(os.environ['ROS_DOMAIN_ID'])>=120):
    raise SystemExit('Use run_vio_suite.py with an isolated simulation')
cv2.setNumThreads(1)
rclpy.init(args=[])
n=rclpy.create_node('vio_trial')
pub=n.create_publisher(Twist,'/cmd_vel',5)
gt=[];vio=[];vio_cov=[];features=[];cmd=[]
last_feature_t=-1.0
TRIU_FLAT=[r*6+c for r in range(6) for c in range(r,6)]
speed={'speed20':0.2,'speed60':0.6,'long':0.5}.get(case,0.35)
pi=math.pi
wrap=lambda a:math.atan2(math.sin(a),math.cos(a))
clip=lambda a,b:max(-b,min(a,b))
def stamp(m):
    return m.header.stamp.sec+m.header.stamp.nanosec*1e-9

def odom(m,rows,cov_rows=None):
    t=stamp(m)
    if rows and t<=rows[-1][0]:return
    p=m.pose.pose.position;q=m.pose.pose.orientation
    rows.append((t,p.x,p.y,p.z,q.x,q.y,q.z,q.w))
    if cov_rows is not None:
        c=m.pose.covariance
        cov_rows.append((t,*(float(c[idx]) for idx in TRIU_FLAT)))

detector=cv2.FastFeatureDetector_create(threshold=15,nonmaxSuppression=True)
feature_queue=queue.Queue(maxsize=64)
feature_error=None
def _feature_worker():
    global feature_error
    try:
        while True:
            item=feature_queue.get()
            if item is None:
                break
            t,encoding,width,height,step,raw_bytes=item
            a=np.frombuffer(raw_bytes,dtype=np.uint8).reshape(height,step)
            gray=a[:,:width] if step==width else cv2.cvtColor(a.reshape(height,width,3),cv2.COLOR_RGB2GRAY if encoding=='rgb8' else cv2.COLOR_BGR2GRAY)
            features.append((t,len(detector.detect(gray)),float(gray.std())))
            if len(features) in [15,35,65]:cv2.imwrite(str(out/f'camera_{len(features)}.png'),gray)
    except BaseException as exc:
        feature_error=exc
feature_thread=threading.Thread(target=_feature_worker,name='feature_io',daemon=True)
feature_thread.start()

def image(m):
    global last_feature_t
    t=stamp(m)
    if last_feature_t>=0.0 and t-last_feature_t<0.3:return
    if m.encoding not in ('mono8','rgb8','bgr8','8UC1'):return
    try:
        feature_queue.put_nowait((t,m.encoding,m.width,m.height,m.step,bytes(m.data)))
        last_feature_t=t
    except queue.Full:
        pass

from recorder import Recorder
rec=Recorder(n,out,teach=rep==2)
odom_qos=QoSProfile(depth=512, reliability=ReliabilityPolicy.BEST_EFFORT)
n.create_subscription(Odometry,'/simulation/odom',lambda m:odom(m,gt),odom_qos)
n.create_subscription(Odometry,'/ov_msckf/odom_base',lambda m:odom(m,vio,vio_cov),odom_qos)
n.create_subscription(Image,'/go2/camera/infra1/image_raw',image,qos)
def drive(v=0.,w=0.):
    msg=Twist();msg.linear.x=float(v);msg.angular.z=float(w);pub.publish(msg)

def run():
    started=time.monotonic();prev=-1.;t0=None;end=None;angle=0.;stage=0
    waypoints=[(-1.25,9),(1.25,9),(1.25,3),(-1.25,3)]
    lastprint=-10
    while rclpy.ok():
        rclpy.spin_once(n,timeout_sec=0.02)
        for _ in range(64):
            prev_counts=(len(gt),len(vio))
            rclpy.spin_once(n,timeout_sec=0.0)
            if (len(gt),len(vio))==prev_counts:
                break
        if feature_error is not None:raise feature_error
        if time.monotonic()-started>600:raise RuntimeError('wall timeout')
        if not gt or not vio:
            if time.monotonic()-started>80:raise RuntimeError('no initialized VIO or truth')
            continue
        t,x,y,z,qx,qy,qz,qw=gt[-1]
        if t==prev:continue
        prev=t; yaw=math.atan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz))
        if t0 is None:
            if t-vio[0][0]<2 or t<4 or not pub.get_subscription_count():continue
            t0=t; ox=x;oy=y;old=yaw
            print('start',t,x,y,z,yaw,flush=True)
        elapsed=t-t0;angle+=wrap(yaw-old);old=yaw
        if elapsed-lastprint>=10:
            print(round(elapsed,1),round(x,2),round(y,2),round(z,3),round(angle,2),stage,len(vio),flush=True)
            lastprint=elapsed
        if z<0.16:raise RuntimeError('fall')
        if elapsed>dict(long=220,rectangle=150,turn=45).get(case,100):raise RuntimeError('route timeout')
        v=w=0.
        if end is not None:
            if t-end>=1.0 and vio[-1][0]>=end+0.9:break
        elif case=='static':
            if elapsed>=60:end=t
        elif case=='turn':
            left=2*pi-angle
            if left<0.035:end=t
            else:w=min(.65,max(.22,left*1.5))
        elif case=='rectangle':
            if stage==4:
                e=wrap(pi/2-yaw)
                if abs(e)<.045:end=t
                else:w=math.copysign(min(.7,max(.2,abs(e)*1.6)),e)
            else:
                dx=waypoints[stage][0]-x;dy=waypoints[stage][1]-y
                dist=math.hypot(dx,dy);e=wrap(math.atan2(dy,dx)-yaw)
                if dist<.115:stage+=1
                else:
                    w=clip(1.7*e,.7)
                    if abs(e)<.45:v=min(speed,max(.16,dist*.8))
        else:
            left=(51 if case=='long' else 10)-(x-ox)
            if abs(y-oy)>.88:raise RuntimeError('lateral deviation')
            if left<.04:end=t
            else:
                w=clip(1.7*wrap(-yaw-math.atan((y-oy)*1.15)),.65)
                v=speed
        drive(v,w);cmd.append((t,v,w))
    return t0,end,t

reason=''
try:
    start,stop,finish=run()
except Exception as e:
    reason=str(e);print('ERROR',repr(e),flush=True)
    start=cmd[0][0] if cmd else None;stop=finish=gt[-1][0] if gt else None
finally:
    drive();n.destroy_node();rclpy.try_shutdown()
    feature_queue.put(None)
    feature_thread.join()
if not reason and feature_error is not None:
    reason=str(feature_error)
for k,a in [('raw_gt',gt),('raw_vio',vio),('features',features),('commands',cmd)]:
    np.savetxt(out/(k+'.txt'),np.asarray(a),fmt='%.9f')
cov_arr=np.asarray(vio_cov,dtype=np.float64)
if len(cov_arr):
    assert cov_arr.shape==(len(vio),22)
    cov_arr.tofile(out/'raw_vio_cov.bin')
capture=rec.close()
vio_arr=np.asarray(vio,dtype=np.float64)
vio_missing=max(0,int(round((vio_arr[-1,0]-vio_arr[0,0])/0.002))+1-len(vio_arr)) if len(vio_arr)>=2 else 0
vio_max_gap=float(np.diff(vio_arr[:,0]).max()) if len(vio_arr)>=2 else None
capture.update(vio_samples=len(vio_arr),vio_cov_cols=22 if len(cov_arr) else 0,
               vio_missing_samples=vio_missing,vio_max_gap_s=vio_max_gap)
if not reason and (len(rec.times)<10 or rec.times[0]>start or rec.times[-1]<finish-.3 or (rep!=2 and not rec.imu)):
    reason='missing data'
info=dict(capture=capture,case=case,repeat=rep,start=start,stop=stop,finish=finish,speed=speed,reason=reason)
(out/'run.json').write_text(json.dumps(info,indent=2))
print(info,flush=True)
if reason:sys.exit(1)
(out/'DONE').touch()
