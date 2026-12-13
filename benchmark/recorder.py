"""Record synchronized simulated camera packets, retaining independent IMU times."""
from collections import deque
import cv2
import numpy as np
from sensor_msgs.msg import Image, Imu, CameraInfo
from rclpy.qos import qos_profile_sensor_data as qos, QoSProfile, ReliabilityPolicy

def timestamp(m):
    return m.header.stamp.sec + 1e-9*m.header.stamp.nanosec

class Recorder:
    def __init__(self,node,path,teach=False):
        self.path=path
        topics={'rgb':'color/image_raw'}
        if not teach:
            topics.update(left='infra1/image_raw',right='infra2/image_raw',depth='depth/image_rect_raw')
        self.queues={k:deque(maxlen=20) for k in topics}
        self.files={k:open(path/(k+'.bin'),'wb',buffering=1024**2) for k in topics}
        self.received={k:0 for k in topics}
        self.times=[]
        self.imu=[]
        self.max_off=0.
        self.calib={}
        for k,t in topics.items():
            node.create_subscription(Image,'/go2/camera/'+t,lambda m,k=k:self.push(m,k),qos)
            node.create_subscription(CameraInfo,'/go2/camera/'+t.split('/')[0]+'/camera_info',lambda m,k=k:self.info(m,k),qos)
        if not teach:node.create_subscription(Imu,'/go2/camera/imu',self.motion,QoSProfile(depth=512, reliability=ReliabilityPolicy.BEST_EFFORT))

    def motion(self,m):
        a,w=m.linear_acceleration,m.angular_velocity
        t=timestamp(m)
        if not self.imu or self.imu[-1][0]<t:self.imu.append((t,a.x,a.y,a.z,w.x,w.y,w.z))

    def info(self,m,k):
        if k not in self.calib:
            self.calib[k]=dict(k=m.k.tolist(),p=m.p.tolist(),d=m.d.tolist(),frame=m.header.frame_id)

    def push(self,m,k):
        t=timestamp(m)
        if not self.received[k]:print(k,t,m.encoding,m.width,m.height,m.step,flush=True)
        self.received[k]+=1
        assert (m.width,m.height)==(424,240)
        data=m.data
        if k=='depth':
            assert m.encoding=='32FC1' and m.step==424*4 and not m.is_bigendian
        elif k=='rgb':
            assert m.encoding in ['rgb8','bgr8'] and m.step==424*3
            if m.encoding=='bgr8':data=np.frombuffer(data,np.uint8).reshape(240,424,3)[:,:,::-1].tobytes()
        elif m.encoding in ['rgb8','bgr8']:
            data=cv2.cvtColor(np.frombuffer(data,np.uint8).reshape(240,424,3),cv2.COLOR_RGB2GRAY if m.encoding=='rgb8' else cv2.COLOR_BGR2GRAY)
        else: assert m.encoding in ['mono8','8UC1'] and m.step==424
        queues=self.queues
        queues[k].append((t,data))
        while all(queues.values()):
            ts=[q[0][0] for q in queues.values()]
            if max(ts)-min(ts)>.005001:
                for q in queues.values():
                    if q[0][0]==min(ts):q.popleft()
                continue
            t=queues['rgb'][0][0]
            self.max_off=max(self.max_off,max(ts)-min(ts))
            for key,q in queues.items():self.files[key].write(q.popleft()[1])
            self.times.append(t)
            if len(self.times)%300==0:print('sync',len(self.times),self.received,len(self.imu),flush=True)

    def close(self):
        for f in self.files.values():f.close()
        for name,rows in [('frames',self.times),('imu',self.imu)]:
            np.savetxt(self.path/(name+'.txt'),rows,fmt='%.9f')
        return dict(received=self.received,synced=len(self.times),max_skew=self.max_off,imu=len(self.imu),calibration=self.calib)
