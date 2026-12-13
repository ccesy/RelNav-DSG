#!/usr/bin/env python3
"""Read-only Go2 sensor/TF and dynamic standing verification.

Run against `run.sh run robot:=go2`. This never commands joints or /cmd_vel.
Standing is checked over simulation time, with an independent wall timeout.
Odometry must be the configured 3D simulator ground-truth base pose.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import yaml
from smoke_test import cloud_stats, image_stats
from validate_go2 import JOINTS, OPTICAL_FRAMES


def attitude(q):
    values = [q.x,q.y,q.z,q.w]
    assert all(math.isfinite(x) for x in values), 'Nonfinite body orientation'
    norm = math.sqrt(sum(x*x for x in values))
    assert abs(norm-1) < .02, f'Invalid body quaternion norm: {norm}'
    x,y,z,w = [v/norm for v in values]
    return (math.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),
            math.asin(max(-1.,min(1.,2*(w*y-z*x)))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timeout',type=float,default=120,help='Wall seconds for readiness and standing test')
    parser.add_argument('--stand-seconds',type=float,default=5,help='Simulation seconds to monitor standing')
    parser.add_argument('--settle-seconds',type=float,default=2,help='Simulation seconds after sensor readiness to settle')
    parser.add_argument('--height-min',type=float,default=.20)
    parser.add_argument('--height-max',type=float,default=.55)
    parser.add_argument('--max-tilt',type=float,default=.30,help='Maximum absolute body roll/pitch, radians')
    parser.add_argument('--max-drift',type=float,default=.10,help='Maximum XY displacement in standing window, metres')
    parser.add_argument('--bridge',type=Path,default=Path(__file__).resolve().parents[1]/'go2/config/bridge.yaml')
    parser.add_argument('--cloud-bridge',type=Path,default=Path(__file__).resolve().parents[1]/'go2/config/cloud_bridge.yaml')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--save-rgb',type=Path,help='Save one actual head RGB camera frame')
    args = parser.parse_args()
    if args.timeout <= 0 or args.stand_seconds <= 0 or args.settle_seconds < 0:
        parser.error('Time limits must be positive (settle-seconds may be zero)')
    if not 0 < args.height_min < args.height_max or args.max_drift <= 0 or args.max_tilt <= 0:
        parser.error('Invalid standing thresholds')
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from rclpy.parameter import Parameter
    from nav_msgs.msg import Odometry
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import CameraInfo,Image,Imu,JointState,PointCloud2
    from tf2_ros import Buffer,TransformListener

    types = {'nav_msgs/msg/Odometry':Odometry,'sensor_msgs/msg/Image':Image,
             'sensor_msgs/msg/CameraInfo':CameraInfo,'sensor_msgs/msg/Imu':Imu,
             'sensor_msgs/msg/JointState':JointState,'sensor_msgs/msg/PointCloud2':PointCloud2}
    entries = yaml.safe_load(args.bridge.read_text())
    entries += yaml.safe_load(args.cloud_bridge.read_text())
    expected = {e['ros_topic_name']:types[e['ros_type_name']] for e in entries
                if e['direction']=='GZ_TO_ROS' and e['ros_type_name'] in types}
    expected['/clock'] = Clock
    assert sum(t is Image for t in expected.values()) == 4
    assert sum(t is CameraInfo for t in expected.values()) == 4
    rclpy.init()
    node = rclpy.create_node('go2_sensor_standing_smoke',parameter_overrides=[Parameter('use_sim_time',value=True)])
    buffer = Buffer();listener = TransformListener(buffer,node)
    records = {topic:{'count':0} for topic in expected}
    errors = {};stamps = {};clock=[];latest={};standing=[]
    required = {'base_link','camera_link','camera_imu_frame',*OPTICAL_FRAMES,
                *[f'{leg}_{part}' for leg in ('FL','FR','RL','RR') for part in ('hip','thigh','calf')]}
    phase = {'name':'readiness'}
    max_joint_error = [0.]

    def callback(topic,typ,msg):
        record=records[topic];record['count']+=1
        if hasattr(msg,'header'):
            stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
            previous=stamps.setdefault(topic,[stamp,stamp])
            if stamp < previous[1]-1e-9:errors[topic]='Timestamp moved backwards during test'
            previous[1]=stamp;record['frame_id']=msg.header.frame_id
        try:
            if typ is Clock:
                value=msg.clock.sec+msg.clock.nanosec*1e-9
                if not clock:clock.extend([value,value])
                clock[1]=value
            elif typ is Odometry:
                assert msg.header.frame_id=='odom' and msg.child_frame_id=='base_link', 'Wrong odometry frames'
                xyz=msg.pose.pose.position
                position=(xyz.x,xyz.y,xyz.z)
                assert all(math.isfinite(v) for v in position)
                roll,pitch=attitude(msg.pose.pose.orientation)
                latest['odom']={'stamp':stamp,'position':position,'roll':roll,'pitch':pitch}
                if phase['name']=='standing':standing.append(latest['odom'].copy())
            elif typ is JointState:
                assert len(msg.position)==len(msg.name), 'Missing joint positions'
                positions=dict(zip(msg.name,msg.position))
                assert JOINTS <= positions.keys(), f'Missing Go2 joints: {sorted(JOINTS-positions.keys())}'
                assert all(math.isfinite(positions[j]) for j in JOINTS)
                record['joints']=sorted(JOINTS);latest['joints']=positions
                if phase['name']=='standing':
                    max_joint_error[0]=max(max_joint_error[0],max(abs(positions[j]) for j in JOINTS))
            elif typ is Imu:
                values=[getattr(vec,k) for vec in (msg.linear_acceleration,msg.angular_velocity) for k in ('x','y','z')]
                assert all(math.isfinite(v) for v in values)
                assert msg.header.frame_id=='camera_imu_frame'
            elif not record.get('valid'):
                if typ is Image:
                    assert msg.header.frame_id in OPTICAL_FRAMES
                    record.update(image_stats(msg))
                    if topic.endswith('/color/image_raw'):latest['rgb']=msg
                elif typ is CameraInfo:
                    assert msg.header.frame_id in OPTICAL_FRAMES
                    assert msg.k[0]>0 and msg.k[4]>0 and msg.width>0 and msg.height>0
                    record.update(width=msg.width,height=msg.height,fx=msg.k[0],projection_tx=msg.p[3])
                elif typ is PointCloud2:
                    assert msg.header.frame_id == 'camera_color_frame', 'Fortress point XYZ must use the FLU camera frame'
                    record.update(cloud_stats(msg))
            record['valid']=True
        except (AssertionError,ValueError,KeyError) as exc:
            errors[topic]=str(exc) or 'Invalid message'

    subscriptions=[node.create_subscription(typ,topic,
                   lambda m,topic=topic,typ=typ:callback(topic,typ,m),qos_profile_sensor_data)
                   for topic,typ in expected.items()]
    report={'ok':False,'topics':records,'commands_sent':False}
    deadline=time.monotonic()+args.timeout
    try:
        while time.monotonic()<deadline:
            rclpy.spin_once(node,timeout_sec=.1)
            missing=sorted(f for f in required if not buffer.can_transform('odom',f,Time()))
            if (not errors and all(r.get('valid') and r['count']>=2 for r in records.values())
                    and not missing and clock and clock[1]>clock[0]
                    and all(last>first for first,last in stamps.values())):
                break
        else:
            raise RuntimeError(f'Readiness timeout; missing/invalid topics: '
                               f'{[t for t,r in records.items() if not r.get("valid") or r["count"]<2]}; '
                               f'TF: {missing}; errors: {errors}')
        stereo=buffer.lookup_transform('camera_infra1_optical_frame','camera_infra2_optical_frame',Time())
        t=stereo.transform.translation
        baseline=math.sqrt(t.x*t.x+t.y*t.y+t.z*t.z)
        assert abs(baseline-.05)<1e-5, f'Stereo baseline {baseline}'
        right=records['/go2/camera/infra2/camera_info']
        assert abs(-right['projection_tx']/right['fx']-baseline)<1e-4, 'CameraInfo stereo baseline differs from TF'
        report['stereo_baseline_m']=baseline
        report['tf_frames_verified']=sorted(required)
        phase['name']='settling';settle_until=clock[1]+args.settle_seconds
        while clock[1]<settle_until and time.monotonic()<deadline:
            rclpy.spin_once(node,timeout_sec=.1)
        assert clock[1]>=settle_until,'Simulation stopped during settling'
        phase['name']='standing';start=clock[1];stop=start+args.stand_seconds
        samples_before={t:r['count'] for t,r in records.items()}
        stamps_before={t:v[1] for t,v in stamps.items()}
        while clock[1]<stop and time.monotonic()<deadline:
            rclpy.spin_once(node,timeout_sec=.1)
        phase['name']='done'
        assert clock[1]>=stop, 'Simulation did not advance through standing window'
        assert len(standing)>=10, 'Insufficient 3D base pose samples'
        assert not errors,errors
        assert all(records[t]['count']>count for t,count in samples_before.items()), 'Sensor stream stopped during test'
        assert all(stamps[t][1]>value for t,value in stamps_before.items()), 'Sensor timestamp stopped during test'
        heights=[p['position'][2] for p in standing]
        max_tilt=max(max(abs(p['roll']),abs(p['pitch'])) for p in standing)
        drift=max(math.dist(p['position'][:2],standing[0]['position'][:2]) for p in standing)
        report['standing']={'simulation_seconds':clock[1]-start,'samples':len(standing),
                            'body_height_m':[min(heights),max(heights)],
                            'max_abs_roll_pitch_rad':max_tilt,'max_xy_drift_m':drift,
                            'max_joint_deviation_from_stand_rad':max_joint_error[0],
                            'last_joint_positions':{j:latest['joints'][j] for j in sorted(JOINTS)}}
        assert args.height_min<=min(heights) and max(heights)<=args.height_max, 'Body height outside standing interval'
        assert max(heights)-min(heights)<.05, 'Body height is unstable'
        assert max_tilt<args.max_tilt, 'Go2 is not upright'
        assert drift<args.max_drift, 'Go2 drifts while standing'
        assert max_joint_error[0]<.35, 'Leg joints do not hold the standing pose'
        if args.save_rgb:
            from PIL import Image as PILImage
            msg=latest['rgb'];assert msg.encoding=='rgb8', msg.encoding
            args.save_rgb.parent.mkdir(parents=True,exist_ok=True)
            PILImage.frombytes('RGB',(msg.width,msg.height),bytes(msg.data),'raw','RGB',msg.step).save(args.save_rgb)
            report['rgb_image']=str(args.save_rgb)
        report['ok']=True
    except (AssertionError,RuntimeError,ValueError) as exc:
        report['error']=str(exc)
    finally:
        node.destroy_node();rclpy.shutdown()
    print(json.dumps(report,indent=2,sort_keys=True))
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    return 0 if report['ok'] else 1


if __name__=='__main__':
    sys.exit(main())
