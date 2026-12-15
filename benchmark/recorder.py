"""Record synchronized simulated camera packets, retaining independent IMU times."""
from collections import deque
import queue
import threading
import cv2
import numpy as np
from sensor_msgs.msg import Image, Imu, CameraInfo
from rclpy.qos import qos_profile_sensor_data as qos, QoSProfile, ReliabilityPolicy

def timestamp(m):
    return m.header.stamp.sec + 1e-9*m.header.stamp.nanosec

def _encode_frame(key, encoding, width, height, step, raw_bytes):
    if key=='depth':
        assert encoding=='32FC1' and step==width*4
        return raw_bytes
    if key=='rgb':
        assert encoding in ['rgb8','bgr8'] and step==width*3
        if encoding=='bgr8':
            return np.frombuffer(raw_bytes,np.uint8).reshape(height,width,3)[:,:,::-1].tobytes()
        return raw_bytes
    if encoding in ['rgb8','bgr8']:
        code=cv2.COLOR_RGB2GRAY if encoding=='rgb8' else cv2.COLOR_BGR2GRAY
        return cv2.cvtColor(np.frombuffer(raw_bytes,np.uint8).reshape(height,width,3),code).tobytes()
    assert encoding in ['mono8','8UC1'] and step==width
    return raw_bytes

class Recorder:
    def __init__(self,node,path,teach=False):
        self.path=path
        topics={'rgb':'color/image_raw'}
        if not teach:
            topics.update(left='infra1/image_raw',right='infra2/image_raw',depth='depth/image_rect_raw')
        self.queues={k:deque(maxlen=32) for k in topics}
        self.files={k:open(path/(k+'.bin'),'wb',buffering=1024**2) for k in topics}
        self.received={k:0 for k in topics}
        self.times=[]
        self.imu=[]
        self.max_off=0.
        self.calib={}
        self._write_queue=queue.Queue(maxsize=256)
        self._writer_error=None
        self._writer_thread=threading.Thread(target=self._writer_loop,name='recorder_io',daemon=True)
        self._writer_thread.start()
        img_qos=QoSProfile(depth=16, reliability=ReliabilityPolicy.BEST_EFFORT)
        for k,t in topics.items():
            node.create_subscription(Image,'/go2/camera/'+t,lambda m,k=k:self.push(m,k),img_qos)
            node.create_subscription(CameraInfo,'/go2/camera/'+t.split('/')[0]+'/camera_info',lambda m,k=k:self.info(m,k),qos)
        if not teach:node.create_subscription(Imu,'/go2/camera/imu',self.motion,QoSProfile(depth=512, reliability=ReliabilityPolicy.BEST_EFFORT))

    def _writer_loop(self):
        try:
            while True:
                packet=self._write_queue.get()
                if packet is None:
                    break
                for key,(encoding,width,height,step,raw_bytes) in packet.items():
                    self.files[key].write(_encode_frame(key,encoding,width,height,step,raw_bytes))
        except BaseException as exc:
            self._writer_error=exc

    def motion(self,m):
        a,w=m.linear_acceleration,m.angular_velocity
        t=timestamp(m)
        if not self.imu or self.imu[-1][0]<t:self.imu.append((t,a.x,a.y,a.z,w.x,w.y,w.z))

    def info(self,m,k):
        if k not in self.calib:
            self.calib[k]=dict(k=m.k.tolist(),p=m.p.tolist(),d=m.d.tolist(),frame=m.header.frame_id)

    def push(self,m,k):
        if self._writer_error is not None:
            raise self._writer_error
        t=timestamp(m)
        if not self.received[k]:print(k,t,m.encoding,m.width,m.height,m.step,flush=True)
        self.received[k]+=1
        assert (m.width,m.height)==(640,480) and not m.is_bigendian
        queues=self.queues
        queues[k].append((t,(m.encoding,m.width,m.height,m.step,bytes(m.data))))
        while all(queues.values()):
            ts=[q[0][0] for q in queues.values()]
            if max(ts)-min(ts)>.005001:
                for q in queues.values():
                    if q[0][0]==min(ts):q.popleft()
                continue
            t=queues['rgb'][0][0]
            self.max_off=max(self.max_off,max(ts)-min(ts))
            packet={key:q.popleft()[1] for key,q in queues.items()}
            self._write_queue.put(packet)
            self.times.append(t)
            if len(self.times)%300==0:print('sync',len(self.times),self.received,len(self.imu),flush=True)

    def close(self):
        self._write_queue.put(None)
        self._writer_thread.join()
        for f in self.files.values():f.close()
        if self._writer_error is not None:
            raise self._writer_error
        for name,rows in [('frames',self.times),('imu',self.imu)]:
            np.savetxt(self.path/(name+'.txt'),rows,fmt='%.9f')
        return dict(received=self.received,synced=len(self.times),max_skew=self.max_off,imu=len(self.imu),calibration=self.calib)
