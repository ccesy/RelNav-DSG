"""Independent live Go2 replay of the 10 m teach route, using GuideNav's actual velocity output."""
from pathlib import Path
import json,sys,os,shutil,subprocess,time,signal
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'guide'))
from replay import Recorder,config,cv2,rclpy,np
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data as qos
from geometry_msgs.msg import Twist

if not (os.getenv('IGN_PARTITION','').startswith('go2_trial_') and os.getenv('ROS_LOCALHOST_ONLY')=='1'
        and os.getenv('ROS_DOMAIN_ID')=='178'):
    raise SystemExit('Use benchmark/live.sh to isolate this simulated robot')
out=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE/'live'
out.mkdir(parents=True,exist_ok=False)
src=HERE/'guide/straight'
shutil.copytree(src/'topomap',out/'topomap')
teach=np.loadtxt(src/'teach_indices.txt',dtype=int).tolist()
cv2.setNumThreads(1)
agent=Recorder(config(out))
agent.vpr_only=False
agent.map_indices={id(img):i for i,img in enumerate(agent.topomap_images)}
agent.start_navigation()
node=agent.ros_node
images=[]; gt=[]; rows=[]
def stamp(m):return m.header.stamp.sec+m.header.stamp.nanosec*1e-9
def receive(m):
    if m.encoding!='rgb8':raise ValueError(m.encoding)
    images[:]=[(stamp(m),m)]
def truth(m):
    p=m.pose.pose.position;q=m.pose.pose.orientation
    gt.append([stamp(m),p.x,p.y,p.z,q.x,q.y,q.z,q.w])
node.create_subscription(Image,'/go2/camera/color/image_raw',receive,qos)
node.create_subscription(Odometry,'/simulation/odom',truth,qos)
# The only controller input is current RGB. Truth below only ends tests and logs measurements.
def command(v,w):
    msg=Twist();msg.linear.x=float(v);msg.angular.z=float(w)
    agent.cmd_vel_pub.publish(msg)

def drive():
    prev=-1.; origin=None; start=time.monotonic(); tnext=3.
    while time.monotonic()-start<480.:
        rclpy.spin_once(node,timeout_sec=.1)
        if not (images and gt and agent.cmd_vel_pub.get_subscription_count()):
            if time.monotonic()-start>65: raise RuntimeError('Go2 not ready')
            continue
        t,img=images[-1]
        if t<tnext or t<=prev: continue
        prev=t
        tnext=max(t,tnext)+.25 if t-tnext>.25 else tnext+.25
        if origin is None:origin=np.array(gt[-1])
        bgr=cv2.cvtColor(np.frombuffer(img.data,np.uint8).reshape(240,424,3),cv2.COLOR_RGB2BGR)
        row=agent.observe(len(rows),bgr,teach)
        v,w=row.get('v',0),row.get('w',0)
        if not np.isfinite([v,w]).all():return 'invalid_command'
        command(v,w)
        rows.append(dict(t=t,**row))
        if len(rows)%20==0:
            print('progress',round(t,2),gt[-1][:4],v,w,flush=True)
            cv2.imwrite(str(out/f'{len(rows):04d}.png'),bgr)
        if agent.reached_goal:return 'goal'
        x,y,z=gt[-1][1:4]
        if z<.16:return 'fall'
        if abs(y)>1.0 or x>-9. or x<-21.:return 'outside_corridor'
        if t>40 and np.hypot(x-origin[1],y-origin[2])<.20:return 'no_progress'
        if t>215:return 'timeout'
    return 'wall_timeout'

cmd=['./run.sh','headless','robot:=go2','locomotion:=true','ground_truth_topics:=true',
     'camera_width:=424','camera_height:=240','camera_rate:=15','imu_rate:=500',
     'world_profile:=fast','x:=-20','y:=0','yaw:=0']
reason='error'
with (out/'sim.log').open('w') as log:
    sim=subprocess.Popen(cmd,cwd=HERE.parent/'environments',start_new_session=True,stdout=log,stderr=subprocess.STDOUT)
    try:
        reason=drive()
        command(0.,0.)
        finish=gt[-1][0]+1.
        wait=time.monotonic()
        while gt[-1][0]<finish and time.monotonic()-wait<6:rclpy.spin_once(node,timeout_sec=.05)
    finally:
        command(0.,0.)
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGKILL):
            try:os.killpg(sim.pid,sig)
            except ProcessLookupError:break
            time.sleep(2);sim.poll()
        sim.wait(timeout=5)
        node.destroy_node()
        rclpy.try_shutdown()
        np.savetxt(out/'raw_gt.txt',gt,fmt='%.9f')
        (out/'commands.json').write_text(json.dumps(rows,default=float))
        stats=dict(reason=reason,steps=len(rows),start=gt[0] if gt else None,end=gt[-1] if gt else None)
        print(stats)
        (out/'run.json').write_text(json.dumps(stats,indent=2))
