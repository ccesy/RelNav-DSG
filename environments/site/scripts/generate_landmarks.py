#!/usr/bin/env python3
"""Generate original colored interaction props; these are NOT ManiSkill assets."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def element(parent, tag, value=None, **attrs):
    child = ET.SubElement(parent, tag, attrs)
    if value is not None:
        child.text = str(value)
    return child


def box(link, name, center, size, color, collision=True):
    for kind in ('visual', 'collision') if collision else ('visual',):
        node = element(link, kind, name=name+'_'+kind)
        element(node,'pose',' '.join(map(str,[*center,0,0,0])))
        element(element(element(node,'geometry'),'box'),'size',' '.join(map(str,size)))
        if kind == 'visual':
            material=element(node,'material')
            element(material,'ambient',color); element(material,'diffuse',color)
        else:
            ode=element(element(element(node,'surface'),'friction'),'ode')
            element(ode,'mu',.45);element(ode,'mu2',.45)


def save(name, pieces, mass=0):
    out=ROOT/'models'/name;out.mkdir(parents=True,exist_ok=True)
    root=ET.Element('sdf',version='1.9');model=element(root,'model',name=name)
    element(model,'static','false' if mass else 'true')
    link=element(model,'link',name='body')
    if mass:
        inertial=element(link,'inertial'); element(inertial,'pose','0 0 0.18 0 0 0')
        element(inertial,'mass',mass);tensor=element(inertial,'inertia')
        for axis in ('ixx','iyy','izz'):element(tensor,axis,mass*.36**2/6)
        for axis in ('ixy','ixz','iyz'):element(tensor,axis,0)
    for piece in pieces:box(link,*piece)
    ET.indent(root);ET.ElementTree(root).write(out/'model.sdf',encoding='utf-8',xml_declaration=True)
    (out/'model.config').write_text(f'<model><name>{name}</name><version>1.0</version><sdf version="1.9">model.sdf</sdf><description>Original local semantic landmark, not a downloaded ManiSkill asset.</description></model>\n')
    (out/'PROVENANCE.json').write_text(json.dumps({'source':'original project geometry','license':'Apache-2.0','mass_kg':mass,'modifications':[]},indent=2)+'\n')


def main():
    for name,color in [('red_push_box','0.9 0.04 0.03 1'),('blue_push_box','0.02 0.23 0.95 1')]:
        pieces=[('body',(0,0,.18),(.36,.36,.36),color,True)]
        for sign in [-1,1]:
            pieces.extend([(f'cross_v_{sign}',(sign*.181,0,.18),(.002,.055,.25),'1 1 1 1',False),
                           (f'cross_h_{sign}',(sign*.182,0,.18),(.002,.25,.055),'1 1 1 1',False)])
        pieces.append(('top_stripe',(0,0,.361),(.36,.07,.002),'1 1 1 1',False))
        save(name,pieces,mass=1.2)
    save('yellow_display_table',[
        ('top',(0,0,.49),(1.8,.65,.06),'0.98 0.73 0.03 1',True),
        ('left_leg',(-.7,0,.23),(.1,.5,.46),'0.12 0.15 0.19 1',True),
        ('right_leg',(.7,0,.23),(.1,.5,.46),'0.12 0.15 0.19 1',True)])
    save('cyan_beacon',[
        ('base',(0,0,.06),(.45,.45,.12),'0.08 0.12 0.18 1',True),
        ('post',(0,0,.55),(.08,.08,.98),'0.12 0.18 0.22 1',True),
        ('sign',(0,0,1.15),(.58,.10,.4),'0.01 0.85 0.85 1',True),
        ('stripe',(0,-.051,1.15),(.38,.002,.08),'1 1 1 1',False)])
    print('Generated 2 dynamic push boxes, yellow display table and cyan beacon.')


if __name__=='__main__':main()
