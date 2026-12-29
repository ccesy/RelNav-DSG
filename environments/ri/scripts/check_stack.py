#!/usr/bin/env python3
"""离线核对 RI 仿真接口、示例地图和本次闭环试验记录，无需启动 Gazebo。"""
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from build_model import build_model
from sensors import add_sensors, sensor_urdf

HERE=Path(__file__).resolve().parents[1]
REPORTS=HERE.parents[1]/'docs/ri/stack'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transforms(robot):
    # URDF 的固定关节和站姿关节均按零偏移求相对 base_link 的变换。
    joints={j.find('child').get('link'): j for j in robot.findall('joint')}
    def pose(name):
        if name=='base_link':
            return np.eye(4)
        j=joints[name]
        origin=j.find('origin')
        local=np.eye(4)
        if origin is not None:
            local[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
            local[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
        return pose(j.find('parent').get('link')) @ local
    return pose


def main():
    for angle in (0,10,30):
        pitch=math.radians(angle)
        model=build_model(HERE/'.assets').find('model')
        add_sensors(model,pitch)
        assert math.isclose(sum(float(x.text) for x in model.findall('link/inertial/mass')),7.10314779)
        assert len(model.findall("joint[@type='revolute']"))==12
        assert sorted(int(x.text) for x in model.findall('link/sensor/update_rate'))==[30,30,30,500]
        tf=transforms(ET.fromstring(sensor_urdf(pitch)))
        left=tf('camera_infra1_optical_frame')
        right=tf('camera_infra2_optical_frame')
        np.testing.assert_allclose((np.linalg.inv(left)@right)[:3,3],[.05,0.,0.],atol=1e-7)
        if angle!=10:
            continue
        for folder in ('map','chair_map'):
            root=HERE/'demo'/folder
            version=read(root/'active_version.json')['active_version']
            loc=root/'versions'/version
            manifest=read(loc/'manifest.json')
            for name,entry in manifest['files'].items():
                assert entry['sha256']==digest(loc/name),name
            np.testing.assert_allclose(np.reshape(manifest['calibration']['T_base_camera'],(3,4)),
                                       tf('camera_color_optical_frame')[:3],atol=1e-7)
            assert (root/'atlas_manifest.json').read_bytes()==(loc/'atlas_manifest.json').read_bytes()
    for name in ('click','patrolFinal','semFinal'):
        d=read(REPORTS/(name+'.json'))
        assert d['route']['waypoints']>0 and d['commands']['/cmd_vel']>0 and all(d['tf'].values())
        assert any(s['id']==d['route']['id'] and s['status']==3 for s in d['events'])
    event=read(REPORTS/'patrol/report.json')
    assert event['arrived_count']==event['qualified_photo_count']==event['planned_count']==1
    assert event['checkpoints'][0]['photo_sha256']==digest(REPORTS/'patrol/v00_walk_req3.png')
    for folder in ('follow','followRepeat','modular'):
        path=REPORTS/folder
        summary=read(path/'summary.json')
        for file in summary['events']:
            event=read(path/file)
            assert event['session_id']==summary['session_id']
            assert event['sha256']==digest(path/event['photo'])
    print('RI sensors, transforms, maps, navigation status and evidence verified')


if __name__=='__main__':
    main()
