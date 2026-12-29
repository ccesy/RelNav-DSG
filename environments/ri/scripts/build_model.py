#!/usr/bin/env python3
"""从 HTDW 无臂 URDF 和 RI-4438 训练碰撞体生成 Gazebo Fortress 模型。"""
import argparse
import math
from pathlib import Path
import xml.etree.ElementTree as ET


# 训练初始角直接折入各连杆位姿。关节读数为相对站姿的偏移，机械限位同步平移。
STAND = {'hip': 0., 'thigh': 0.9, 'calf': -1.8}


def put(parent, name, value):
    ET.SubElement(parent, name).text = str(value)


def vec(s):
    return tuple(map(float, s.split()))


def fmt(values):
    return ' '.join(format(v, '.15g') for v in values)


def add_collision(link, geom):
    # MJCF 的盒边和柱长为半长，四元数顺序为 wxyz。训练文件中的圆柱只绕 X 或 Y 轴旋转。
    col = ET.SubElement(link, 'collision', name=geom.attrib['name'])
    w, x, y, z = vec(geom.get('quat', '1 0 0 0'))
    if z or x * y:
        raise ValueError(f"Unsupported collision rotation {geom.attrib}")
    put(col, 'pose', fmt((*vec(geom.attrib['pos']), 2*math.atan2(x, w), 2*math.atan2(y, w), 0)))
    kind = geom.attrib['type']
    shape = ET.SubElement(ET.SubElement(col, 'geometry'), kind)
    size = vec(geom.attrib['size'])
    if kind == 'box':
        put(shape, 'size', fmt(2*v for v in size))
    elif kind == 'cylinder':
        put(shape, 'radius', size[0])
        put(shape, 'length', 2*size[1])
    elif kind == 'sphere':
        put(shape, 'radius', size[0])
        # 训练实体配置 ri_4438_constants.FULL_COLLISION 覆盖 XML 的足端摩擦。
        friction = ET.SubElement(ET.SubElement(col, 'surface'), 'friction')
        ode = ET.SubElement(friction, 'ode')
        put(ode, 'mu', 0.6)
        put(ode, 'mu2', 0.6)
    else:
        raise ValueError(f"Unsupported collision geometry {kind}")


def add_link(model, source, body, directory, pose, armature):
    name = source.attrib['name']
    link = ET.SubElement(model, 'link', name=name)
    put(link, 'pose', fmt(pose))
    # 足端仍是具有独立质量与惯量的固定连杆。接触球依训练定义挂在 calf。
    data = source.find('inertial')
    mass = data.find('mass').attrib['value']
    xyz = data.find('origin').attrib['xyz']
    inertia = data.find('inertia').attrib
    ref = body.find('inertial').attrib
    order = ('ixx', 'iyy', 'izz', 'ixy', 'ixz', 'iyz')
    if (float(mass) != float(ref['mass']) or vec(xyz) != vec(ref['pos']) or
            tuple(float(inertia[k]) for k in order) != vec(ref['fullinertia'])):
        raise ValueError(f"URDF and RI-4438 inertial data differ for {name}")
    inertial = ET.SubElement(link, 'inertial')
    put(inertial, 'pose', xyz + ' ' + data.find('origin').attrib['rpy'])
    put(inertial, 'mass', mass)
    matrix = ET.SubElement(inertial, 'inertia')
    # Fortress 的 DART 后端没有关节 armature 字段。可选实验近似为绕轴的薄圆盘，
    # 主轴增加 J，另外两轴各增加 J/2，惯量张量仍满足三角不等式。质量、质心不变。
    # 与只增加广义质量矩阵对角项的 MJCF 不同，此法也会改变上游连杆的耦合惯性。
    tensor = dict(inertia)
    if armature and body.find('joint') is not None:
        axis = vec(body.find('joint').attrib['axis'])
        for k, component in zip(order[:3], axis):
            tensor[k] = float(inertia[k]) + .5 * armature * (1 + component**2)
    for k in order:
        put(matrix, k, tensor[k])
    source_visual = source.find('visual')
    visual = ET.SubElement(link, 'visual', name=name+'_visual')
    origin = source_visual.find('origin').attrib
    put(visual, 'pose', origin['xyz']+' '+origin['rpy'])
    mesh = ET.SubElement(ET.SubElement(visual, 'geometry'), 'mesh')
    stl = directory / source_visual.find('geometry/mesh').attrib['filename']
    put(mesh, 'uri', stl.resolve(strict=True).as_uri())
    color = source_visual.find('material/color').attrib['rgba']
    material = ET.SubElement(visual, 'material')
    for channel in ('ambient', 'diffuse'):
        put(material, channel, color)
    for geom in body.findall("geom[@group='3']"):
        add_collision(link, geom)


def build_model(root, armature=0.):
    if not math.isfinite(armature) or armature < 0.:
        raise ValueError('Expected nonnegative finite rotor inertia')
    urdf = root / 'HTDW_Opendog/ri-4530/urdf/ri-4530.urdf'
    mjcf = root / 'HT_Quadruped_mjlab/src/assets/robots/ri_4438/xmls/ri_4438.xml'
    robot = ET.parse(urdf)
    bodies = {b.attrib['name']: b for b in ET.parse(mjcf).iter('body')}
    sdf = ET.Element('sdf', version='1.9')
    model = ET.SubElement(sdf, 'model', name='ri', canonical_link='base_link')
    put(model, 'pose', bodies['base_link'].attrib['pos']+' 0 0 0')
    put(model, 'self_collide', 'false')
    poses = {'base_link': (0.,)*6}
    # 本体仅有俯仰初始旋转，髋轴沿 X 且初始角为零。显式合成各子连杆在模型系的位姿。
    for source in robot.findall('joint'):
        name, kind = source.attrib['name'], source.attrib['type']
        parent = source.find('parent').attrib['link']
        child = source.find('child').attrib['link']
        origin = source.find('origin').attrib
        x, y, z, _, pitch, _ = poses[parent]
        dx, dy, dz = vec(origin['xyz'])
        if (vec(origin['rpy']) != (0., 0., 0.) or
                (dx, dy, dz) != vec(bodies[child].attrib['pos'])):
            raise ValueError(f"Unexpected joint origin for {name}")
        joint = ET.SubElement(model, 'joint', name=name, type=kind)
        put(joint, 'parent', parent)
        put(joint, 'child', child)
        angle = 0.
        if kind == 'revolute':
            role = name.split('_')[1]
            angle = STAND[role]
            axis = ET.SubElement(joint, 'axis')
            xyz = source.find('axis').attrib['xyz']
            ref = bodies[child].find('joint').attrib
            if (ref['name'] != name or vec(ref['axis']) != vec(xyz)
                    or (angle and vec(xyz) != (0., 1., 0.))):
                raise ValueError(f"Joint axis mismatch for {name}")
            put(axis, 'xyz', xyz)
            limits = ET.SubElement(axis, 'limit')
            values = source.find('limit').attrib
            for key in ('lower', 'upper'):
                put(limits, key, float(values[key])-angle)
            # 训练使用 4438 电机上限。URDF 标注 9.5 rad/s，训练模型使用 20 rad/s。
            put(limits, 'effort', values['effort'])
            put(limits, 'velocity', 20.)
            dynamics = ET.SubElement(axis, 'dynamics')
            put(dynamics, 'damping', .02)
            put(dynamics, 'friction', .06)
        elif kind != 'fixed':
            raise ValueError(f"Unexpected joint type {kind}")
        c, s = math.cos(pitch), math.sin(pitch)
        poses[child] = (x+c*dx+s*dz, y+dy, z-s*dx+c*dz, 0., pitch+angle, 0.)
    for source in robot.findall('link'):
        name = source.attrib['name']
        add_link(model, source, bodies[name], urdf.parent, poses[name], armature)
    ET.SubElement(model, 'plugin', filename='libri_locomotion.so', name='indoor_ri::VelocityPolicy')
    return sdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1]/".assets",
                        help='包含 HTDW_Opendog 和 HT_Quadruped_mjlab 的目录')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--armature', type=float, default=0.,
                        help='子连杆附加轴向惯量近似值（kg·m²），默认 0 保留 URDF 原值')
    args = parser.parse_args()
    sdf = build_model(args.root, args.armature)
    ET.indent(sdf, space='  ')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(sdf).write(args.output, encoding='utf-8', xml_declaration=True)


if __name__ == '__main__':
    main()
