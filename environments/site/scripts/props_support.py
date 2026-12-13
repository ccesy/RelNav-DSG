"""Local asset discovery and conservative initial placement bounds (stdlib only)."""
from pathlib import Path
import math
import struct
import xml.etree.ElementTree as ET


def transform(point, pose):
    x, y, z, r, p, w = pose
    cr, sr, cp, sp, cw, sw = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(w), math.sin(w)
    a, b, c = point
    return (x + cw*cp*a + (cw*sp*sr-sw*cr)*b + (cw*sp*cr+sw*sr)*c,
            y + sw*cp*a + (sw*sp*sr+cw*cr)*b + (sw*sp*cr-cw*sr)*c,
            z - sp*a + cp*sr*b + cp*cr*c)


def values(text):
    return [float(v) for v in (text or '0 0 0 0 0 0').split()]


def mesh_vertices(path):
    if path.suffix.lower() == '.obj':
        with path.open(errors='replace') as stream:
            for line in stream:
                if line.startswith('v '):
                    yield tuple(map(float, line.split()[1:4]))
    elif path.suffix.lower() == '.stl':
        data = path.read_bytes()
        count = struct.unpack_from('<I', data, 80)[0] if len(data) >= 84 else 0
        if len(data) == 84 + count*50:
            for i in range(count):
                for offset in (12, 24, 36):
                    yield struct.unpack_from('<fff', data, 84+i*50+offset)
        else:
            for line in data.decode(errors='replace').splitlines():
                if line.strip().startswith('vertex '):
                    yield tuple(map(float, line.split()[1:4]))
    else:
        raise ValueError(f'Bounding parser requires OBJ/STL collision mesh: {path}')


def resolve_uri(uri, model_dir):
    if uri.startswith('model://'):
        path = model_dir.parent / uri[len('model://'):]
    elif uri.startswith('file://'):
        raise ValueError('Absolute file URIs are not portable')
    else:
        path = model_dir / uri
    path = path.resolve()
    if not path.is_relative_to(model_dir.parent.resolve()):
        raise ValueError(f'Asset path escapes local models directory: {uri}')
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def model_bounds(model_dir):
    """AABB of collision geometry at the model's initial joint configuration."""
    model = ET.parse(model_dir / 'model.sdf').getroot().find('model')
    entities = {e.get('name'): e for e in list(model) if e.tag in ('link', 'frame', 'joint')}

    def in_model(point, pose_element, default_frame='__model__', trail=()):
        pose = values(pose_element.text if pose_element is not None else None)
        parent = pose_element.get('relative_to', default_frame) if pose_element is not None else default_frame
        point = transform(point, pose)
        if parent in ('__model__', model.get('name'), ''):
            return point
        if parent in trail or parent not in entities:
            raise ValueError(f'Invalid frame path: {parent}')
        entity = entities[parent]
        implicit = entity.findtext('child', '__model__') if entity.tag == 'joint' else entity.get('attached_to', '__model__')
        return in_model(point, entity.find('pose'), implicit, (*trail, parent))

    points = []
    for link in model.findall('link'):
        for col in link.findall('collision'):
            geo = col.find('geometry')
            mesh = geo.find('mesh')
            if mesh is not None:
                scale = values(mesh.findtext('scale', '1 1 1'))
                vertices = [tuple(a*b for a,b in zip(v,scale))
                            for v in mesh_vertices(resolve_uri(mesh.findtext('uri'), model_dir))]
                lo = [min(p[i] for p in vertices) for i in range(3)]
                hi = [max(p[i] for p in vertices) for i in range(3)]
            else:
                if geo.find('box') is not None:
                    size = values(geo.findtext('box/size'))
                elif geo.find('cylinder') is not None:
                    size = [2*float(geo.findtext('cylinder/radius'))]*2 + [float(geo.findtext('cylinder/length'))]
                elif geo.find('sphere') is not None:
                    size = [2*float(geo.findtext('sphere/radius'))]*3
                else:
                    raise ValueError('Unsupported collision geometry')
                lo, hi = [[sign*v/2 for v in size] for sign in (-1, 1)]
            for x in (lo[0],hi[0]):
                for y in (lo[1],hi[1]):
                    for z in (lo[2],hi[2]):
                        points.append(in_model((x,y,z),col.find('pose'),link.get('name')))
    if not points:
        raise ValueError(f'No collision geometry in {model_dir}')
    return [[min(p[i] for p in points) for i in range(3)],
            [max(p[i] for p in points) for i in range(3)]]


def placed_bounds(model_dir, pose):
    lo, hi = model_bounds(model_dir)
    corners = [transform((x,y,z),pose) for x in (lo[0],hi[0])
               for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]
    low = [min(p[i] for p in corners) for i in range(3)]
    high = [max(p[i] for p in corners) for i in range(3)]
    return {'bounds':[low[0],low[1],high[0],high[1]], 'z_min':low[2], 'z_max':high[2]}
