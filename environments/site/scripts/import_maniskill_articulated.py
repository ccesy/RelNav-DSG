#!/usr/bin/env python3
"""Convert the vendored ManiSkill cartpole MJCF and build an original drawer.

No runtime dependency on ManiSkill/SAPIEN. Run from any cwd. The cabinet is a
project-original asset, NOT a PartNet download: that source is unavailable.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import xml.etree.ElementTree as ET

SITE = Path(__file__).resolve().parents[1]
COLORS = {'navy': '0.025 0.08 0.13 1', 'cyan': '0.015 0.65 0.75 1',
          'orange': '1 0.32 0.025 1', 'yellow': '1 0.82 0.02 1',
          'white': '0.92 0.95 0.94 1', 'dark': '0.08 0.10 0.12 1'}


def element(parent, tag, text=None, **attrs):
    node = ET.SubElement(parent, tag, attrs)
    if text is not None:
        node.text = str(text)
    return node


def values(items):
    return ' '.join(f'{v:.10g}' for v in items)


def pose(node, xyz, rpy=(0, 0, 0), **attrs):
    element(node, 'pose', values([*xyz, *rpy]), **attrs)


def inertia(link, mass, size, center=(0, 0, 0)):
    inertial = element(link, 'inertial')
    pose(inertial, center)
    element(inertial, 'mass', mass)
    tensor = element(inertial, 'inertia')
    x, y, z = size
    for name, value in {'ixx': mass*(y*y+z*z)/12, 'iyy': mass*(x*x+z*z)/12,
                        'izz': mass*(x*x+y*y)/12, 'ixy': 0, 'ixz': 0, 'iyz': 0}.items():
        element(tensor, name, value)


def shape(link, name, xyz, size, color, typ='box', rpy=(0,0,0), collision=True):
    for kind in (['collision', 'visual'] if collision else ['visual']):
        node = element(link, kind, name=f'{name}_{kind}')
        pose(node, xyz, rpy)
        geom = element(element(node, 'geometry'), typ)
        if typ == 'box':
            element(geom, 'size', values(size))
        elif typ == 'cylinder':
            element(geom, 'radius', size[0]); element(geom, 'length', size[1])
        elif typ == 'sphere':
            element(geom, 'radius', size[0])
        if kind == 'visual':
            material = element(node, 'material')
            element(material, 'ambient', COLORS[color]); element(material, 'diffuse', COLORS[color])
        else:
            ode = element(element(element(node, 'surface'), 'friction'), 'ode')
            element(ode, 'mu', 0.6); element(ode, 'mu2', 0.6)


def joint(model, name, typ, parent, child, axis=None, limits=None, xyz=(0,0,0)):
    node = element(model, 'joint', name=name, type=typ)
    element(node, 'parent', parent); element(node, 'child', child)
    pose(node, xyz)
    if axis:
        ax = element(node, 'axis'); element(ax, 'xyz', values(axis))
        limit = element(ax, 'limit')
        for key, value in zip(['lower', 'upper', 'effort', 'velocity'], limits):
            element(limit, key, value)
        dynamics = element(ax, 'dynamics'); element(dynamics, 'damping', 1.5)
        element(dynamics, 'friction', 0.05)
    return node


def controller(model, name, topic, p, d, effort):
    plugin = element(model, 'plugin', filename='ignition-gazebo-joint-position-controller-system',
                     name='ignition::gazebo::systems::JointPositionController')
    for key, value in {'joint_name':name, 'topic': topic, 'p_gain':p, 'i_gain':0,
                       'd_gain':d, 'cmd_max':effort, 'cmd_min':-effort}.items():
        element(plugin, key, value)


def state_publisher(model, topic, names):
    plugin = element(model, 'plugin', filename='ignition-gazebo-joint-state-publisher-system',
                     name='ignition::gazebo::systems::JointStatePublisher')
    element(plugin, 'topic', topic)
    for name in names: element(plugin, 'joint_name', name)


def save(root, name, title, sdf, metadata, license_text):
    directory=root/'models'/name
    directory.mkdir(parents=True, exist_ok=True)
    ET.indent(sdf, space='  ')
    ET.ElementTree(sdf).write(directory/'model.sdf', encoding='utf-8', xml_declaration=True)
    config=ET.Element('model')
    element(config,'name',title); element(config,'version','1.0')
    element(config,'sdf','model.sdf', version='1.9')
    element(config,'description',metadata['description'])
    ET.indent(config,space='  ')
    ET.ElementTree(config).write(directory/'model.config',encoding='utf-8',xml_declaration=True)
    (directory/'asset.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+'\n')
    (directory/'LICENSE.txt').write_text(license_text)
    if name == 'ms_cartpole':
        (directory/'CC-BY-NC-4.0.txt').write_bytes((root/'assets/maniskill_cartpole/CC-BY-NC-4.0.txt').read_bytes())
    return metadata


def cartpole(root):
    source=root/'assets/maniskill_cartpole/cartpole.xml'
    original=ET.parse(source).getroot()
    body=original.find('worldbody/body[@name="cart"]')
    pos=list(map(float,body.get('pos').split()))
    half=list(map(float,body.find('geom').get('size').split()))
    slider=body.find('joint'); limits=list(map(float,slider.get('range').split()))
    pole=original.find('default/default[@class="pole"]/geom')
    ends=list(map(float,pole.get('fromto').split()))
    length=math.dist(ends[:3],ends[3:]); radius=float(pole.get('size'))
    sdf=ET.Element('sdf',version='1.9'); model=element(sdf,'model',name='ms_cartpole')
    element(model,'static','false'); element(model,'self_collide','false')
    base=element(model,'link',name='base'); inertia(base,30,(4.1,.5,1),center=(0,0,.5))
    shape(base,'foot',(0,0,.035),(4.15,.65,.07),'navy')
    for x in [-1.9,1.9]: shape(base,f'leg_{x}',(x,0,.52),(.10,.5,.97),'navy')
    for name in ['rail1','rail2']:
        g=original.find(f'worldbody/geom[@name="{name}"]')
        shape(base,name,list(map(float,g.get('pos').split())),[.02,4.0],'white','cylinder',rpy=(0,math.pi/2,0))
    joint(model,'world_fixed','fixed','world','base')
    cart=element(model,'link',name='cart'); pose(cart,pos)
    size=[2*h for h in half]; inertia(cart,float(body.find('geom').get('mass')),size)
    shape(cart,'cart',(0,0,0),size,'cyan')
    shape(cart,'handle',(0,-.175,0),(.24,.035,.07),'yellow',collision=False)
    joint(model,'slider','prismatic','base','cart',(1,0,0),[*limits,100,1.0])
    pole_link=element(model,'link',name='pole'); pose(pole_link,pos)
    inertia(pole_link,float(pole.get('mass')),(radius*2,radius*2,length),center=(0,0,length/2))
    shape(pole_link,'shaft',(0,0,length/2),(radius,length),'orange','cylinder')
    for z in [0,length]: shape(pole_link,f'cap_{z}',(0,0,z),(radius,),'yellow','sphere')
    joint(model,'hinge_1','revolute','cart','pole',(0,1,0),[-1.2,1.2,5,1.0])
    controller(model,'slider','/props/cartpole/slide_cmd',80,15,100)
    controller(model,'hinge_1','/props/cartpole/hinge_cmd',30,4,5)
    state_publisher(model,'/props/cartpole/joint_states',['slider','hinge_1'])
    metadata={'model_name':'ms_cartpole','description':'Actual ManiSkill bundled cartpole MJCF converted to a controllable cyan/orange science exhibit.',
              'source_url':'https://github.com/mani-skill/ManiSkill/blob/main/mani_skill/envs/tasks/control/assets/cartpole.xml',
              'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
              'source_kind':'ManiSkill repository MJCF; not PartNet',
              'bounds_min':[-2.075,-.325,0], 'bounds_max':[2.075,.325,2.045],
              'swept_bounds_min':[-2.78,-.325,0], 'swept_bounds_max':[2.78,.325,2.045],
              'joints':{'slider':{'type':'prismatic','limits':limits,'topic':'/props/cartpole/slide_cmd'},
                        'hinge_1':{'type':'revolute','limits':[-1.2,1.2],'topic':'/props/cartpole/hinge_cmd'}},
              'joint_state_topic':'/props/cartpole/joint_states',
              'modifications':['Converted MJCF capsule into cylinder plus spheres. Preserved cart size/mass, rail geometry, slider travel, pole length/mass.',
                'Added world-fixed pedestal and PD controllers; enabled external collision; added hinge travel limits/damping for stable exhibit.',
                'Assigned cyan cart, orange pole, yellow tips for visual navigation; this is not the original control benchmark.'],
              'license':'ManiSkill repository license / asset notice CC-BY-NC-4.0; see vendored UPSTREAM_LICENSE and upstream source.'}
    license_text='Source: '+metadata['source_url']+'\n\nAsset license notice: https://github.com/mani-skill/ManiSkill#license (CC BY-NC 4.0 for assets).\nAttribution: ManiSkill contributors; original cartpole task follows DeepMind Control Suite.\nLocal conversion, colors, controllers and pedestal documented in asset.json.\n\n'+(root/'assets/maniskill_cartpole/UPSTREAM_LICENSE').read_text()
    return save(root,'ms_cartpole','ManiSkill cyan cart / orange pendulum',sdf,metadata,license_text)


def cabinet(root):
    sdf=ET.Element('sdf',version='1.9'); model=element(sdf,'model',name='interactive_drawer_cabinet')
    element(model,'static','false'); element(model,'self_collide','false')
    base=element(model,'link',name='cabinet_base'); inertia(base,25,(1.0,.62,1.0),center=(0,0,.5))
    shape(base,'plinth',(0,0,.045),(1,.62,.09),'navy')
    shape(base,'back',(0,.295,.55),(1,.03,.92),'cyan')
    for x in [-.48,.48]: shape(base,f'side_{x}',(x,0,.55),(.04,.62,.92),'cyan')
    shape(base,'top',(0,0,1.02),(1.04,.65,.06),'cyan')
    shape(base,'shelf',(0,0,.28),(.94,.60,.035),'white')
    shape(base,'divider',(0,0,.67),(.94,.60,.03),'white')
    shape(base,'lower_front',(0,-.305,.18),(.92,.035,.17),'navy')
    # Highly visible orange upper drawer, physical shell/open interior.
    drawer=element(model,'link',name='drawer'); pose(drawer,(0,0,.84))
    inertia(drawer,2,(.90,.55,.27))
    shape(drawer,'bottom',(0,-.005,-.13),(.90,.55,.025),'white')
    shape(drawer,'front',(0,-.295,0),(.94,.045,.29),'orange')
    shape(drawer,'back',(0,.255,0),(.90,.025,.27),'white')
    for x in [-.44,.44]: shape(drawer,f'wall_{x}',(x,-.015,0),(.02,.52,.27),'white')
    shape(drawer,'pull',(0,-.34,0),(.30,.045,.04),'yellow')
    joint(model,'world_fixed','fixed','world','cabinet_base')
    joint(model,'drawer_slide','prismatic','cabinet_base','drawer',(0,-1,0),[0,.38,100,.5])
    controller(model,'drawer_slide','/props/cabinet/cmd_pos',160,35,100)
    state_publisher(model,'/props/cabinet/joint_states',['drawer_slide'])
    metadata={'model_name':'interactive_drawer_cabinet','description':'Project-original cyan cabinet with an orange physical prismatic drawer; not a downloaded ManiSkill/PartNet asset.',
              'source_kind':'project_original','bounds_min':[-.52,-.3625,0], 'bounds_max':[.52,.325,1.05],
              'swept_bounds_min':[-.52,-.7425,0], 'swept_bounds_max':[.52,.325,1.05],
              'joints':{'drawer_slide':{'type':'prismatic','limits':[0,.38],'topic':'/props/cabinet/cmd_pos'}},
              'joint_state_topic':'/props/cabinet/joint_states','front_direction':'-Y',
              'license':'Apache-2.0 (project-original generated geometry)',
              'notes':['Base fixed to world; drawer remains dynamic and collidable.',
                       'The topic drives a simulated actuator; the current car has no arm or gripper.']}
    return save(root,'interactive_drawer_cabinet','Cyan cabinet with orange sliding drawer',sdf,metadata,
                'Original geometry and generated SDF: this project. Licensed under Apache-2.0.\nhttps://www.apache.org/licenses/LICENSE-2.0\nThis model is NOT PartNet-Mobility and contains no restricted PartNet assets.\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site-root',type=Path,default=SITE)
    args=parser.parse_args(); root=args.site_root
    models=[cartpole(root),cabinet(root)]
    result={'status':'complete','models':models,
            'partnet_download_status':'Official processed asset host unavailable (ManiSkill issue #1489); official alternative requires access approval. No gated files used.',
            'source_archive_sha256':'b91ed974985a015c2d3814dd5904b8af48f5f8869bf5e339f7d14bad2c8e4a24'}
    (root/'assets/partnet-integration.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
