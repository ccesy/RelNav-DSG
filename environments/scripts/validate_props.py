#!/usr/bin/env python3
"""Validate imported, local Gazebo props without starting a simulator."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET


def resolve_uri(uri: str, model_file: Path, models: Path) -> Path:
    if uri.startswith('model://'):
        path = models / uri[len('model://'):]
    elif uri.startswith('file://'):
        path = Path(uri[len('file://'):])
    else:
        assert '://' not in uri, f'Network dependency: {uri}'
        path = model_file.parent / uri
    path = path.resolve()
    assert path.is_relative_to(models.resolve()), f'Asset outside packaged models: {path}'
    assert path.is_file(), f'Missing mesh/texture: {path}'
    return path


def validate(site: Path) -> dict:
    models = site / 'models'
    files = sorted(models.glob('ms_*/model.sdf'))
    cabinet = models / 'interactive_drawer_cabinet/model.sdf'
    if cabinet.exists():
        files.append(cabinet)
    assert files, f'No converted ManiSkill props in {models}'
    report = {'models': [], 'ok': False}
    env = dict(os.environ, IGN_GAZEBO_RESOURCE_PATH=str(models.resolve()))
    for path in files:
        root = ET.parse(path).getroot()
        model = root.find('model')
        assert model is not None
        name = model.get('name')
        assert name == path.parent.name, f'{path}: model name does not match folder'
        config = ET.parse(path.parent / 'model.config').getroot()
        assert config.findtext('sdf') == 'model.sdf'
        result = subprocess.run(['ign', 'sdf', '-k', str(path)], env=env,
                                capture_output=True, text=True)
        assert result.returncode == 0, f'{path}: {result.stdout}\n{result.stderr}'
        assert model.findtext('static', 'false') == 'false', f'{name}: interaction prop is static'
        links = model.findall('link')
        assert links and model.findall('.//visual'), f'{name}: missing links/visuals'
        assert model.findall('.//collision'), f'{name}: no collision geometry'
        for link in links:
            inertial = link.find('inertial')
            assert inertial is not None, f'{name}/{link.get("name")}: missing inertial'
            assert float(inertial.findtext('mass', '0')) > 0
            inertia = inertial.find('inertia')
            assert inertia is not None
            values = [float(inertia.findtext(field, '0'))
                      for field in ('ixx', 'iyy', 'izz', 'ixy', 'ixz', 'iyz')]
            assert all(math.isfinite(value) for value in values)
            a, b, c, d, e, f = values
            assert a > 0 and a*b-d*d > 0 and a*b*c+2*d*e*f-a*f*f-b*e*e-c*d*d > 0, \
                f'{name}/{link.get("name")}: inertia is not positive definite'
        resources = []
        if name.startswith('ms_ycb_'):
            visual = path.parent / 'meshes/visual.obj'
            source = visual.read_text()
            assert '\nvn ' in source, f'{name}: Ogre2 needs explicit vertex normals'
            assert f'usemtl {name}_material' in source, f'{name}: material must have a model-unique name'
        for tag in ('uri', 'albedo_map', 'normal_map', 'roughness_map', 'metalness_map'):
            for element in model.findall(f'.//{tag}'):
                if element.text:
                    resources.append(resolve_uri(element.text.strip(), path, models))
        # OBJ texture references are resolved relative to the OBJ/MTL themselves.
        for obj in path.parent.rglob('*.obj'):
            for line in obj.read_text(errors='replace').splitlines():
                if line.startswith('mtllib '):
                    mtl = (obj.parent / line[7:].strip()).resolve()
                    assert mtl.is_file() and mtl.is_relative_to(models.resolve()), str(mtl)
                    for material_line in mtl.read_text(errors='replace').splitlines():
                        if material_line.startswith(('map_Kd ', 'map_Ka ', 'map_Bump ', 'bump ')):
                            texture = (mtl.parent / material_line.split(maxsplit=1)[1]).resolve()
                            assert texture.is_file() and texture.is_relative_to(models.resolve()), str(texture)
        joints = [j for j in model.findall('joint') if j.get('type') != 'fixed']
        for joint in joints:
            lower = float(joint.findtext('axis/limit/lower', '-inf'))
            upper = float(joint.findtext('axis/limit/upper', 'inf'))
            assert math.isfinite(lower) and math.isfinite(upper) and upper > lower
        if joints:
            assert any(j.findtext('parent') == 'world' for j in model.findall('joint')), \
                f'{name}: articulated cabinet needs a world anchor'
            plugins = [p.get('name', '') for p in model.findall('plugin')]
            assert any(n.endswith('JointPositionController') for n in plugins)
            assert any(n.endswith('JointStatePublisher') for n in plugins)
        provenance = list(path.parent.glob('*provenance*')) + list(path.parent.glob('*SOURCE*'))
        licenses = list(path.parent.glob('*LICENSE*')) + list(path.parent.glob('*license*'))
        assert provenance or any((site / 'assets').glob('*.json')), f'{name}: no source manifest'
        assert licenses or (site / 'assets/licenses').is_dir(), f'{name}: no license attribution'
        report['models'].append({'name': name, 'links': len(links), 'dynamic': True,
                                 'movable_joints': len(joints), 'resources': len(resources)})
    assert any(m['movable_joints'] for m in report['models']), 'No articulated prop'
    assert sum(not m['movable_joints'] for m in report['models']) >= 3, 'Need varied rigid props'
    report['ok'] = True
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site', type=Path, default=Path(__file__).resolve().parents[1] / 'site')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = validate(args.site.resolve())
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
