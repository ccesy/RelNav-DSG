#!/usr/bin/env python3
"""Generate the offline indoor site, floor plan and collision-aware metadata.

All lengths are metres. Geometry is deterministic; imported assets are local.
Run from the source checkout or pass --output to a writable directory.
"""
from __future__ import annotations
import argparse
import html
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from props_support import placed_bounds

COLORS = {
    'wall': '0.78 0.81 0.82 1', 'trim': '0.13 0.25 0.31 1',
    'floor': '0.54 0.59 0.61 1', 'office': '0.68 0.73 0.74 1',
    'lab': '0.49 0.66 0.66 1', 'warehouse': '0.63 0.61 0.55 1',
    'lounge': '0.64 0.61 0.67 1', 'corridor': '0.37 0.45 0.49 1',
    'wood': '0.65 0.42 0.23 1', 'steel': '0.22 0.29 0.32 1',
    'blue': '0.12 0.35 0.51 1', 'orange': '0.94 0.48 0.13 1',
    'white': '0.87 0.89 0.86 1', 'screen': '0.08 0.18 0.25 1',
    'green': '0.21 0.45 0.27 1', 'pot': '0.56 0.32 0.22 1',
    'yellow': '0.98 0.79 0.27 1', 'box': '0.60 0.45 0.30 1',
}


def el(parent, tag, text=None, **attrib):
    node = ET.SubElement(parent, tag, attrib)
    if text is not None:
        node.text = str(text)
    return node


def numbers(values):
    return ' '.join(f'{x:.5g}' for x in values)


class Site:
    def __init__(self):
        self.sdf = ET.Element('sdf', version='1.9')
        self.world = el(self.sdf, 'world', name='indoor_site')
        self.obstacles = []
        self.rooms = []
        self.doors = []
        self.count = 0
        self.props = []
        self.setup()

    def setup(self):
        el(self.world, 'gravity', '0 0 -9.81')
        physics = el(self.world, 'physics', name='indoor_physics', type='ignored')
        el(physics, 'max_step_size', '0.002')
        el(physics, 'real_time_factor', '1.0')
        for library, name in [('physics', 'Physics'), ('user-commands', 'UserCommands'),
                              ('scene-broadcaster', 'SceneBroadcaster'),
                              ('sensors', 'Sensors'), ('imu', 'Imu')]:
            plugin = el(self.world, 'plugin', filename=f'ignition-gazebo-{library}-system',
                        name=f'ignition::gazebo::systems::{name}')
            if name == 'Sensors':
                el(plugin, 'render_engine', 'ogre2')
        scene = el(self.world, 'scene')
        el(scene, 'ambient', '0.65 0.65 0.65 1')
        el(scene, 'background', '0.16 0.20 0.24 1')
        el(scene, 'shadows', 'true')
        light = el(self.world, 'light', type='directional', name='indoor_daylight')
        el(light, 'pose', '0 0 18 0 0 0')
        el(light, 'cast_shadows', 'true')
        el(light, 'diffuse', '0.75 0.75 0.72 1')
        el(light, 'specular', '0.12 0.12 0.12 1')
        el(light, 'direction', '-0.25 0.4 -0.88')
        # A roofless inspection view does not obstruct lidar rays inside the walls.
        gui = el(self.world, 'gui', fullscreen='0')
        plugin = el(gui, 'plugin', filename='MinimalScene', name='3D View')
        properties = el(plugin, 'ignition-gui')
        el(properties, 'title', 'Indoor Research Campus · 2400 m²')
        el(properties, 'property', 'false', type='bool', key='showTitleBar')
        el(properties, 'property', 'docked', type='string', key='state')
        el(plugin, 'engine', 'ogre2')
        el(plugin, 'scene', 'scene')
        el(plugin, 'ambient_light', '0.65 0.65 0.65')
        el(plugin, 'background_color', '0.16 0.20 0.24')
        el(plugin, 'camera_pose', '-46 -54 60 0 0.70 0.86')
        for filename, name in [('GzSceneManager', 'Scene Manager'),
                               ('InteractiveViewControl', 'Interactive View Control'),
                               ('CameraTracking', 'Camera Tracking'),
                               ('EntityContextMenuPlugin', 'Entity Context Menu')]:
            plugin = el(gui, 'plugin', filename=filename, name=name)
            properties = el(plugin, 'ignition-gui')
            for key, value, kind in [('state', 'floating', 'string'),
                                     ('showTitleBar', 'false', 'bool'),
                                     ('width', '5', 'double'), ('height', '5', 'double')]:
                el(properties, 'property', value, key=key, type=kind)
        plugin = el(gui, 'plugin', filename='WorldControl', name='World Control')
        props = el(plugin, 'ignition-gui')
        el(props, 'property', 'floating', key='state', type='string')
        el(props, 'property', 'false', key='showTitleBar', type='bool')
        el(props, 'property', '72', key='height', type='double')
        el(props, 'property', '160', key='width', type='double')
        anchors = el(props, 'anchors', target='3D View')
        el(anchors, 'line', own='left', target='left')
        el(anchors, 'line', own='bottom', target='bottom')
        el(plugin, 'play_pause', 'true')
        el(plugin, 'step', 'true')
        el(plugin, 'start_paused', 'false')
        el(plugin, 'use_event', 'true')
        plugin = el(gui, 'plugin', filename='WorldStats', name='World Statistics')
        props = el(plugin, 'ignition-gui')
        el(props, 'property', 'floating', key='state', type='string')
        el(props, 'property', 'false', key='showTitleBar', type='bool')
        el(props, 'property', '110', key='height', type='double')
        el(props, 'property', '290', key='width', type='double')
        anchors = el(props, 'anchors', target='3D View')
        el(anchors, 'line', own='right', target='right')
        el(anchors, 'line', own='bottom', target='bottom')
        for name in ['sim_time', 'real_time', 'real_time_factor']:
            el(plugin, name, 'true')

    def box(self, name, x, y, z, sx, sy, sz, color='wall', collision=True):
        return self.shape(name, (x, y, z), (sx, sy, sz), color, collision)

    def shape(self, name, position, size, color, collision=True, cylinder=False):
        self.count += 1
        model = el(self.world, 'model', name=name)
        el(model, 'static', 'true')
        el(model, 'pose', numbers([*position, 0, 0, 0]))
        link = el(model, 'link', name='body')
        tags = ['collision', 'visual'] if collision else ['visual']
        for tag in tags:
            node = el(link, tag, name=tag)
            geometry = el(node, 'geometry')
            if cylinder:
                geom = el(geometry, 'cylinder')
                el(geom, 'radius', size[0] / 2)
                el(geom, 'length', size[2])
            else:
                el(el(geometry, 'box'), 'size', numbers(size))
            if tag == 'visual':
                material = el(node, 'material')
                for channel in ['ambient', 'diffuse']:
                    el(material, channel, COLORS.get(color, color))
                el(material, 'specular', '0.06 0.06 0.06 1')
        if collision and position[2] + size[2] / 2 > 0.06:
            x, y, z = position
            sx, sy, sz = size
            self.obstacles.append({'name': name, 'bounds': [x-sx/2, y-sy/2, x+sx/2, y+sy/2],
                                   'z_min': z-sz/2, 'z_max': z+sz/2,
                                   'shape': 'cylinder' if cylinder else 'box'})
        return model

    def wall(self, name, a, b, axis, fixed, gaps=()):
        cursor = a
        for center, width in sorted(gaps):
            lo, hi = center-width/2, center+width/2
            if lo > cursor:
                self.wall_piece(f'{name}_{cursor:g}', cursor, lo, axis, fixed)
            # The lintel preserves realistic high lidar returns above an open door.
            args = (center, fixed, 2.75, width, 0.20, 0.5) if axis == 'x' else (fixed, center, 2.75, 0.20, width, 0.5)
            self.box(f'{name}_lintel_{center:g}', *args)
            self.doors.append({'wall': name, 'center': [center, fixed] if axis == 'x' else [fixed, center],
                               'width': width, 'height': 2.5, 'axis': axis})
            cursor = hi
        if cursor < b:
            self.wall_piece(f'{name}_{cursor:g}', cursor, b, axis, fixed)

    def wall_piece(self, name, a, b, axis, fixed):
        args = ((a+b)/2, fixed, 1.5, b-a, 0.20, 3) if axis == 'x' else (fixed, (a+b)/2, 1.5, 0.20, b-a, 3)
        self.box(name, *args)
        # Dark skirting adds close-range texture without extra collision bodies.
        args = ((a+b)/2, fixed, 0.09, b-a, 0.215, 0.18) if axis == 'x' else (fixed, (a+b)/2, 0.09, 0.215, b-a, 0.18)
        self.box(name+'_skirting', *args, color='trim', collision=False)

    def desk(self, name, x, y):
        self.box(name+'_top', x, y, .76, 1.7, .85, .09, 'wood')
        for dx in [-.7, .7]:
            self.box(f'{name}_leg_{dx}', x+dx, y, .36, .10, .7, .72, 'steel')
        self.box(name+'_screen', x, y+.22, 1.04, .56, .08, .40, 'screen')
        self.box(name+'_keyboard', x, y-.15, .82, .46, .18, .025, 'steel', False)
        self.chair(name+'_chair', x, y-.95)

    def chair(self, name, x, y):
        self.box(name+'_seat', x, y, .48, .50, .52, .12, 'blue')
        self.box(name+'_back', x, y-.23, .79, .50, .08, .60, 'blue')
        self.shape(name+'_base', (x,y,.22), (.40,.40,.44), 'steel', cylinder=True)

    def cabinet(self, name, x, y, sx=1.5, sy=.65, h=1.8, color='white'):
        self.box(name, x, y, h/2, sx, sy, h, color)
        self.box(name+'_seam', x, y-sy/2-.006, h/2, .018, .014, h*.95, 'trim', False)
        for dx in [-.08,.08]:
            self.box(name+f'_handle_{dx}', x+dx, y-sy/2-.025, h*.55, .025,.035,.14,'steel',False)

    def plant(self, name, x, y):
        self.shape(name+'_pot', (x,y,.25), (.55,.55,.5), 'pot', cylinder=True)
        self.shape(name+'_leaf', (x,y,.80), (.80,.80,.65), 'green', cylinder=True)

    def shelf(self, name, x, y):
        for dx in [-1.7,1.7]:
            for dy in [-.60,.60]:
                self.box(f'{name}_upright_{dx}_{dy}',x+dx,y+dy,1.25,.10,.10,2.5,'blue')
        for k, z in enumerate([.2,1.05,1.9]):
            self.box(f'{name}_shelf_{k}',x,y,z,3.5,1.3,.10,'orange')
            for j, dx in enumerate([-1.12,0,1.12]):
                self.box(f'{name}_crate_{k}_{j}',x+dx,y,z+.32,.85,.95,.55,'box')

    def furnish(self, room):
        name, kind = room['id'], room['kind']
        x0,y0,x1,y1 = room['bounds']
        xc,yc=(x0+x1)/2,(y0+y1)/2
        if kind in ('office','lab'):
            for i, dx in enumerate([-2.5,2.5]):
                self.desk(f'{name}_desk_{i}',xc+dx,yc)
            self.cabinet(name+'_cabinet',x0+1.3,y1-.6)
            self.plant(name+'_plant',x1-.8,y1-.8)
            if kind=='lab':
                self.cabinet(name+'_instrument',x1-1.2,y0+.85,1.3,1.0,1.5,'steel')
        elif kind=='meeting':
            self.box(name+'_table', xc-1.9,yc,.75,2.0,3.0,.12,'wood')
            self.box(name+'_table_base',xc-1.9,yc,.36,1.1,1.9,.72,'steel')
            for j,dy in enumerate([-1.0,0,1.0]):
                self.chair(f'{name}_chair_{j}',xc-3.4,yc+dy)
                self.chair(f'{name}_east_chair_{j}',xc-.4,yc+dy)
            self.box(name+'_board',x1-.16,yc,1.65,.08,2.7,1.2,'white')
            self.plant(name+'_plant',x1-.8,y1-.8)
        elif kind=='lounge':
            for i,dx in enumerate([-2.5,2.5]):
                self.box(f'{name}_sofa_{i}',xc+dx,yc,.40,1.4,2.6,.8,'blue')
                self.box(f'{name}_sofa_back_{i}',xc+dx+(-.6 if dx<0 else .6),yc,.8,.2,2.6,.7,'blue')
            self.box(name+'_coffee_table',xc-1.5,yc,.4,.7,1.1,.08,'wood')
            self.plant(name+'_plant',x0+.8,y1-.8)
            self.cabinet(name+'_vending',x1-1,y1-.6,1.2,.8,1.9,'orange')
        elif kind=='storage':
            for i,dx in enumerate([-2.4,2.4]):
                self.shelf(f'{name}_rack_{i}',xc+dx,yc+1.2)
            self.box(name+'_pallet',x0+1.5,y0+1.4,.08,1.2,1.1,.16,'wood')
            self.box(name+'_pallet_crate',x0+1.5,y0+1.4,.48,1.0,.9,.64,'box')
        elif kind=='utility':
            for i,dx in enumerate([-3.4,-2.3,2.3,3.4]):
                self.cabinet(f'{name}_server_{i}',xc+dx,y1-.8,.90,.95,2.1,'steel')
                self.box(f'{name}_server_led_{i}',xc+dx,y1-1.285,1.7,.25,.015,.035,'green',False)
            self.cabinet(name+'_power',x1-.8,y0+1.4,1,.8,1.6,'orange')
        elif kind=='warehouse':
            for row,y in enumerate([yc-1.9,yc+1.5]):
                for col,x in enumerate([7.5,16.5,25.5]):
                    # Offset from entry rays: clear door access into broad centre aisle.
                    self.shelf(f'{name}_rack_{row}_{col}',x+2.0,y)
            for i,x in enumerate([4.4,13.3,22.3]):
                self.box(f'{name}_pallet_{i}',x,y1-1,.08,1.2,1.2,.16,'wood')
                self.box(f'{name}_load_{i}',x,y1-1,.55,1,1,.94,'box')

    def build(self):
        self.box('foundation',0,0,-.15,60.4,40.4,.3,'floor')
        self.box('main_corridor_finish',0,0,.006,59.8,4.8,.012,'corridor',False)
        self.box('central_spine_finish',0,0,.009,5.8,39.8,.012,'corridor',False)
        for y in [-10.5,10.5]:
            self.box(f'service_corridor_{y}',0,y,.006,59.8,2.8,.012,'corridor',False)
        # Navigation lane dashes are visuals only; there are no artificial bumps.
        for x in range(-28,30,3):
            self.box(f'route_dash_{x}',x,0,.019,.8,.06,.01,'yellow',False)
        for x in [-30,30]: self.wall(f'exterior_x_{x}',-20,20,'y',x)
        for y in [-20,20]: self.wall(f'exterior_y_{y}',-30,30,'x',y)
        for side,(xa,xb,centers) in enumerate([(-30,-3,[-25.5,-16.5,-7.5]),(3,30,[7.5,16.5,25.5])]):
            for y in [-12,-9,-2.5,2.5,9,12]:
                width=2.4 if side==1 and y==12 else 1.8
                self.wall(f'partition_{side}_{y}',xa,xb,'x',y,[(x,width) for x in centers])
        for x in [-3,3]:
            for ya,yb in [(-20,-12),(-9,-2.5),(2.5,9),(12,20)]:
                self.wall(f'spine_partition_{x}_{ya}',ya,yb,'y',x,[((ya+yb)/2,1.8)])
        # Central axes and service halls form loops; every room opens onto a corridor.
        rows=[(-20,-12),(-9,-2.5),(2.5,9),(12,20)]
        kinds=[['storage','utility','lab','meeting','lounge','office'],
               ['office','meeting','lounge','office','lab','utility'],
               ['lab','office','meeting','lounge','office','lab'],
               ['storage','office','utility','warehouse']]
        labels=[['Archive','Server room','Electronics lab','Training','Cafeteria','Project office'],
                ['Office A','Meeting A','Reception','Office B','Robotics lab','Maintenance'],
                ['Metrology lab','Office C','Meeting B','Breakout','Office D','Prototype lab'],
                ['Parts store','Office E','Power room','Logistics warehouse']]
        for row,(ya,yb) in enumerate(rows):
            for x in [-21,-12,12,21]:
                if row==3 and x>0: continue
                self.wall(f'room_divider_{row}_{x}',ya,yb,'y',x)
            spans=[(-30,-21),(-21,-12),(-12,-3),(3,12),(12,21),(21,30)]
            if row==3: spans=[(-30,-21),(-21,-12),(-12,-3),(3,30)]
            for col,(xa,xb) in enumerate(spans):
                kind=kinds[row][col]
                room={'id':f'room_{row+1}_{col+1}', 'label':labels[row][col], 'kind':kind,
                      'bounds':[xa,ya,xb,yb], 'waypoint':[(xa+xb)/2,(ya+yb)/2]}
                if kind == 'meeting':
                    room['waypoint'][0] += .8
                self.rooms.append(room)
                floor_color=kind if kind in ('office','lab','lounge','warehouse') else 'office'
                self.box(room['id']+'_floor',(xa+xb)/2,(ya+yb)/2,.005,xb-xa-.22,yb-ya-.22,.01,floor_color,False)
                self.furnish(room)
        # Distinctive corridor landmarks, safely outside the travel lane.
        for i,y in enumerate([-18,-14,14,18]):
            self.plant(f'spine_planter_{i}',2.0,y)
        for i,x in enumerate([-27,-18,-9,9,18,27]):
            self.box(f'corridor_bench_{i}',x,1.75,.38,1.8,.5,.12,'wood')
            for dx in [-.6,.6]: self.box(f'corridor_bench_{i}_leg_{dx}',x+dx,1.75,.17,.12,.4,.34,'steel')
        return self

    def write(self, output):
        self.add_props(output)
        for folder in ['worlds','config','docs']:(output/folder).mkdir(parents=True,exist_ok=True)
        ET.indent(self.sdf,space='  ')
        ET.ElementTree(self.sdf).write(output/'worlds/indoor_site.sdf',encoding='utf-8',xml_declaration=True)
        metadata={'world':'indoor_site','units':'metres','size':[60,40], 'area_m2':2400,
                  'wall_height':3.0,'spawn':{'x':0,'y':0,'z':.05,'yaw':0},
                  'corridor_widths':{'main':5,'spine':6,'service':3},
                  'rooms':self.rooms,'doors':self.doors,'obstacles':self.obstacles,
                  'generated_models':self.count,
                  'props':self.props,
                  'notes':['All collision boxes are axis aligned.',
                           'Door lintels above 2.5 m must be ignored by ground navigation.',
                           'Roof intentionally omitted for inspection; room walls remain 3 m tall.']}
        (output/'config/layout.json').write_text(json.dumps(metadata,indent=2)+'\n')
        self.floorplan(output/'docs/floorplan.svg')
        print(f'Generated {len(self.rooms)} rooms, {len(self.doors)} doors, {self.count} models; area 2400 m².')

    def add_props(self, output):
        """Instantiate packaged models, including conservative initial bounds."""
        config = output / 'config/props.json'
        if not config.is_file():
            return
        for prop in json.loads(config.read_text())['props']:
            include = el(self.world, 'include')
            el(include, 'uri', '../models/' + prop['model'] + '/model.sdf')
            el(include, 'name', prop['name'])
            el(include, 'pose', numbers(prop['pose']))
            bounds = placed_bounds(output / 'models' / prop['model'], prop['pose'])
            self.obstacles.append({'name':prop['name'], **bounds,
                                   'shape':'asset_aabb', 'dynamic':prop['kind'] != 'static'})
            self.props.append({**prop, **bounds})
        self.count += len(self.props)

    def floorplan(self, path):
        scale=16
        def rect(x0,y0,x1,y1,fill,extra=''):
            return f'<rect x="{(x0+30)*scale+40:.2f}" y="{(20-y1)*scale+80:.2f}" width="{(x1-x0)*scale:.2f}" height="{(y1-y0)*scale:.2f}" fill="{fill}" {extra}/>'
        items=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="810" viewBox="0 0 1040 810">',
               '<rect width="1040" height="810" fill="#111e28"/>',
               '<text x="40" y="36" fill="#eff5f6" font-family="sans-serif" font-size="24" font-weight="bold">INDOOR RESEARCH CAMPUS</text>',
               '<text x="40" y="61" fill="#a8c1ca" font-family="sans-serif" font-size="14">60 × 40 m · 2400 m² · 22 furnished zones · 3 m walls · Gazebo Fortress</text>',
               rect(-30,-20,30,20,'#65808b')]
        palette={'office':'#b3c6ca','lab':'#81b6b0','lounge':'#b9a9c4','meeting':'#d1c7a5','storage':'#c9ac89','utility':'#a8b2ba','warehouse':'#d4c19d'}
        for room in self.rooms:items.append(rect(*room['bounds'],palette[room['kind']]))
        for obstacle in self.obstacles:
            if obstacle['z_min']>1.5:continue
            color='#263c49' if 'partition' in obstacle['name'] or 'exterior' in obstacle['name'] or 'divider' in obstacle['name'] else '#69818a'
            items.append(rect(*obstacle['bounds'],color))
        for room in self.rooms:
            xa,ya,xb,yb=room['bounds'];x=(xa+xb)/2;y=(ya+yb)/2
            items.append(f'<text x="{(x+30)*scale+40}" y="{(20-y)*scale+80}" text-anchor="middle" fill="#142a35" font-family="sans-serif" font-size="11" font-weight="bold" stroke="#ffffff" stroke-width="2" paint-order="stroke">{html.escape(room["label"])}</text>')
        for prop in self.props:
            x,y=prop['pose'][:2]
            items.append(f'<circle cx="{(x+30)*scale+40}" cy="{(20-y)*scale+80}" r="4" fill="#f26545" stroke="white"><title>{html.escape(prop["label"])}</title></circle>')
        for a,b,c,d in [(-28,0,28,0),(0,-18,0,18),(-28,10.5,28,10.5),(-28,-10.5,28,-10.5)]:
            items.append(f'<path d="M {(a+30)*scale+40} {(20-b)*scale+80} L {(c+30)*scale+40} {(20-d)*scale+80}" stroke="#f4ce6a" stroke-width="2" stroke-dasharray="7 6"/>')
        items.extend(['<circle cx="520" cy="400" r="7" fill="#d65a42" stroke="white" stroke-width="2"/>',
                      '<text x="535" y="392" fill="white" font-family="sans-serif" font-size="12">Spawn (0, 0)</text>',
                      '<text x="40" y="751" fill="#c2d2d8" font-family="sans-serif" font-size="13">Main corridor 5 m · Central spine 6 m · Service corridors 3 m · Doors 1.8–2.4 m</text>',
                      '<text x="40" y="777" fill="#8ba6b3" font-family="sans-serif" font-size="12">Plan shows collision footprints below 1.5 m. +X → east / +Y ↑ north. Furniture is static and collidable.</text>', '</svg>'])
        path.write_text('\n'.join(items)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    Site().build().write(args.output)

if __name__=='__main__':main()
