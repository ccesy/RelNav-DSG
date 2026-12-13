"""Compile the navigation world while keeping the editable source SDF intact."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def can_merge(model):
    # Only the generator's unframed, single-link primitives are safe to flatten.
    if (model.findtext('static') != 'true' or set(model.attrib) != {'name'}
            or [e.tag for e in model] != ['static', 'pose', 'link']
            or model.find('pose').attrib):
        return False
    link = model.find('link')
    return (set(link.attrib) == {'name'} and len(link) > 0
            and all(e.tag in ('collision', 'visual') and 'name' in e.attrib
                    and e.find('pose') is None and e.find('plugin') is None
                    and e.find('geometry') is not None and len(e.find('geometry')) == 1
                    and e.find('geometry')[0].tag in ('box', 'cylinder') for e in link))


def simplify_prop(include, source):
    """Retain the visual and dynamics; replace decomposed meshes with one box."""
    model = ET.parse(source).find('model')
    metadata = source.with_name('provenance.json')
    if model is None or len(model.findall('link')) != 1 or not metadata.is_file():
        return include
    link = model.find('link')
    collisions = link.findall('collision')
    if (model.findtext('static') != 'false'
            or model.find('pose') is not None or not collisions
            or any(c.find('geometry/mesh') is None or c.find('pose') is not None
                   for c in collisions)):
        return include
    low, high = json.loads(metadata.read_text())['bounds']
    size = [b - a for a, b in zip(low, high)]
    center = [(a + b) / 2 for a, b in zip(low, high)]
    model.set('name', include.findtext('name'))
    model.insert(1, deepcopy(include.find('pose')))
    for c in collisions[1:]:
        link.remove(c)
    first = collisions[0]
    first.set('name', 'bounds')
    geometry = first.find('geometry')
    geometry.clear()
    ET.SubElement(ET.SubElement(geometry, 'box'), 'size').text = ' '.join(map(str, size))
    ET.SubElement(first, 'pose').text = ' '.join(map(str, center)) + ' 0 0 0'
    return model


def compile_world(source):
    tree = ET.parse(source)
    world = tree.find('world')
    merged = ET.Element('model', name='indoor_static_geometry')
    ET.SubElement(merged, 'static').text = 'true'
    body = ET.SubElement(merged, 'link', name='body')
    for model in world.findall('model'):
        if not can_merge(model):
            continue
        for shape in model.find('link'):
            shape.set('name', model.get('name') + '_' + shape.get('name'))
            shape.insert(0, deepcopy(model.find('pose')))
            body.append(shape)
        world.remove(model)
    if len(body):
        world.append(merged)
    for item in world.findall('include'):
        uri = item.findtext('uri', '')
        if (uri.startswith('../models/ms_ycb_') and uri.endswith('/model.sdf')
                and [e.tag for e in item] == ['uri', 'name', 'pose']):
            replacement = simplify_prop(item, source.parent / uri)
            if replacement is not item:
                world.remove(item)
                world.append(replacement)
    return tree


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    compile_world(args.source).write(args.output, encoding='utf-8', xml_declaration=True)
