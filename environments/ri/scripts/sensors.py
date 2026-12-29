"""RI-4438 的 D435i 仿真负载、传感器和机器人 TF 共用同一份安装定义。"""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import xacro

from build_model import STAND, put


HERE = Path(__file__).resolve().parents[1]
# 安装面与整机负载来自 ri_4438_d435i_constants.py。双目相对 IMU 的变换、
# 光学坐标系与话题沿用 RelNav 现有 D435i 仿真接口。
IMU_XYZ = (0.170, 0., 0.040)
PITCH = math.radians(30.)
MASS = 0.300
SIZE = (0.025, 0.090, 0.025)


def _camera(pitch):
    """复用既有 Gazebo 传感器定义，使图像参数和左右目基线与 camchain 一致。"""
    source = ET.Element('robot', name='ri', attrib={'xmlns:xacro': 'http://www.ros.org/wiki/xacro'})
    ET.SubElement(source, 'xacro:include', filename=str(HERE.parent/'go2/urdf/d435i.xacro'))
    ET.SubElement(source, 'xacro:d435i', parent='base_link', xyz=' '.join(map(str, IMU_XYZ)),
                  rpy=f'0 {pitch} 0', width='848', height='480', rate='30', imu_rate='500')
    doc = xacro.parse(ET.tostring(source, encoding='unicode'))
    xacro.process_doc(doc)
    camera = ET.fromstring(doc.toxml())
    # Fortress 在同一父节点上配对立体相机。把总质量和盒体惯量按比例分给
    # 两个共址固定连杆，避免重复计入相机质量或把 RGB-D 错当成双目之一。
    x, y, z = SIZE
    for name, mass in (('camera_link', MASS-.001), ('camera_stereo_link', .001)):
        inertial = camera.find(f"link[@name='{name}']/inertial")
        inertial.find('mass').set('value', str(mass))
        moments = (y*y+z*z, x*x+z*z, x*x+y*y)
        for key, moment in zip(('ixx', 'iyy', 'izz'), moments):
            inertial.find('inertia').set(key, str(mass*moment/12))
    return camera


def add_sensors(model, pitch=PITCH):
    """原地为 build_model() 生成的 SDF model 增加物理相机连杆和四路传感器。"""
    camera = _camera(pitch)
    colors = {m.attrib['name']: m.find('color').attrib['rgba'] for m in camera.findall('material')}
    # 仅实体连杆写入 SDF。零质量的光学参考系由 robot_state_publisher 发布。
    for source in camera.findall('link[inertial]'):
        name = source.attrib['name']
        fixed = camera.find(f"joint/child[@link='{name}']/..")
        parent = fixed.find('parent').attrib['link']
        joint = ET.SubElement(model, 'joint', name=fixed.attrib['name'], type='fixed')
        put(joint, 'parent', parent)
        put(joint, 'child', name)
        link = ET.SubElement(model, 'link', name=name)
        origin = fixed.find('origin')
        # camera_stereo_joint 与 camera_link 共址，宏中省略了零位的 origin。
        pose = '0 0 0 0 0 0' if origin is None else origin.attrib['xyz']+' '+origin.attrib['rpy']
        ET.SubElement(link, 'pose', relative_to=parent).text = pose
        inertial = ET.SubElement(link, 'inertial')
        put(inertial, 'mass', source.find('inertial/mass').attrib['value'])
        tensor = ET.SubElement(inertial, 'inertia')
        for key, value in source.find('inertial/inertia').attrib.items():
            put(tensor, key, value)
        for block in source.findall('visual')+source.findall('collision'):
            out = ET.SubElement(link, block.tag, name=block.attrib['name'])
            pose = block.find('origin')
            if pose is not None:
                put(out, 'pose', pose.attrib['xyz']+' '+pose.get('rpy', '0 0 0'))
            shape = block.find('geometry')[0]
            geometry = ET.SubElement(ET.SubElement(out, 'geometry'), shape.tag)
            for key, value in shape.attrib.items():
                put(geometry, key, value)
            if block.tag == 'visual':
                color = colors[block.find('material').attrib['name']]
                material = ET.SubElement(out, 'material')
                for channel in ('ambient', 'diffuse'):
                    put(material, channel, color)
        link.extend(camera.findall(f"gazebo[@reference='{name}']/sensor"))


def sensor_urdf(pitch=PITCH):
    """由站姿关节偏移构造可直接传给 robot_state_publisher 的 robot_description。"""
    urdf = HERE/'.assets/HTDW_Opendog/ri-4530/urdf/ri-4530.urdf'
    robot = ET.parse(urdf).getroot()
    robot.set('name', 'ri')
    robot.remove(robot.find('mujoco'))
    for mesh in robot.iter('mesh'):
        mesh.set('filename', (urdf.parent/mesh.attrib['filename']).resolve(strict=True).as_uri())
    for link in robot.findall('link'):
        link.find('visual/material').set('name', link.attrib['name']+'_material')
    # Gazebo 的关节状态在站姿时为零，先把站姿角并入关节原点，再平移角限位。
    for joint in robot.findall("joint[@type='revolute']"):
        offset = STAND[joint.attrib['name'].split('_')[1]]
        joint.find('origin').set('rpy', f'0 {offset} 0')
        limit = joint.find('limit')
        for key in ('lower', 'upper'):
            limit.set(key, str(float(limit.attrib[key])-offset))
        limit.set('velocity', '20')
    robot.extend(element for element in _camera(pitch) if element.tag != 'gazebo')
    return ET.tostring(robot, encoding='unicode')
