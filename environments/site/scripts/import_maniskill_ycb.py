#!/usr/bin/env python3
"""Convert a pinned ManiSkill YCB archive into self-contained Gazebo SDF props.

Build-time only dependencies: numpy 1.26.x, scipy >=1.11, trimesh 4.5.3,
networkx, Pillow. No ManiSkill/SAPIEN installation is needed at runtime.

Example:
  python import_maniskill_ycb.py --archive /path/to/mani_skill2_ycb.zip
Without --archive the official 25 MB archive is fetched and SHA256 verified.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import trimesh

URL = 'https://huggingface.co/datasets/haosulab/ManiSkill2/resolve/main/data/mani_skill2_ycb.zip'
ARCHIVE_SHA256 = '1551724fd1ac7bad9807ebcf46dd4a788caed5c9499c1225b9bfa080ffbefcb3'
# Nominal plausible masses chosen for interaction, not object-specific measurements.
SELECTION = [
    ('003_cracker_box', 'ms_ycb_cracker_box', 'Red Cheez-It cracker box', 1.0, 0.10),
    ('005_tomato_soup_can', 'ms_ycb_tomato_soup_can', 'Red and white tomato soup can', 1.0, 0.35),
    ('006_mustard_bottle', 'ms_ycb_mustard_bottle', 'Yellow mustard bottle', 1.0, 0.45),
    ('011_banana', 'ms_ycb_banana', 'Yellow curved banana', 1.0, 0.12),
    ('025_mug', 'ms_ycb_mug', 'Black mug with red geometric print', 1.0, 0.25),
    ('003_cracker_box', 'ms_ycb_cracker_box_large', 'Oversized red cracker box for rover pushing', 2.0, 0.8),
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sub(parent, tag, text=None, **attrs):
    e = ET.SubElement(parent, tag, attrs)
    if text is not None:
        e.text = str(text)
    return e


def nums(values):
    return ' '.join(f'{v:.10g}' for v in values)


def write_xml(root, path):
    ET.indent(root, space='  ')
    ET.ElementTree(root).write(path, encoding='utf-8', xml_declaration=True)


def convert(archive, output, asset_id, name, label, scale, mass):
    target = output / 'models' / name
    meshes = target / 'meshes'
    meshes.mkdir(parents=True, exist_ok=True)
    prefix = f'mani_skill2_ycb/models/{asset_id}/'
    hashes = {}
    # Retain only model resources; source geometry and texture files are unchanged.
    for entry in archive.infolist():
        if entry.filename.startswith(prefix) and not entry.is_dir():
            filename = Path(entry.filename).relative_to(prefix)
            if len(filename.parts) != 1:
                raise ValueError('Unexpected nested archive path')
            dest = meshes / filename
            dest.write_bytes(archive.read(entry))
            hashes[str(filename)] = digest(dest)
    metadata = json.loads(archive.read('mani_skill2_ycb/info_pick_v0.json'))[asset_id]
    visual_mesh = trimesh.load(meshes/'textured.obj', force='mesh', process=False)
    # Original OBJ has no vn records, triggering an Ogre2 2.2.5 buffer assertion.
    # Add normals while retaining UVs and the original material/texture files.
    visual_obj = trimesh.exchange.obj.export_obj(visual_mesh, include_normals=True, include_texture=True)
    visual_obj = visual_obj.replace('mtllib material.mtl', f'mtllib {name}.mtl').replace('usemtl material_0', f'usemtl {name}_material')
    # Ogre caches material/texture names across models: each resource needs a
    # unique basename, otherwise every object can inherit the cracker texture.
    shutil.copyfile(meshes/'material_0.png', meshes/f'{name}_albedo.png')
    (meshes/f'{name}.mtl').write_text(f'newmtl {name}_material\nKa 0.8 0.8 0.8\nKd 1 1 1\nKs 0.05 0.05 0.05\nNs 10\nmap_Kd {name}_albedo.png\n')
    (meshes/'visual.obj').write_text(visual_obj)
    raw = trimesh.load(meshes/'collision.ply', force='mesh', process=False)
    visual_vertices = np.asarray([
        list(map(float, line.split()[1:4]))
        for line in (meshes/'textured.obj').read_text().splitlines()
        if line.startswith('v ')
    ])
    all_vertices = np.vstack((raw.vertices, visual_vertices)) * scale
    lower, upper = all_vertices.min(axis=0), all_vertices.max(axis=0)
    offset = np.array([-(lower[0]+upper[0])/2, -(lower[1]+upper[1])/2, -lower[2]])
    parts = []
    skipped_faces = 0
    # Source PLY contains disconnected convex pieces. Hull each connected piece
    # independently, preserving the mug cavity/handle and banana curvature.
    for chunk in raw.split(only_watertight=False):
        vertices = chunk.vertices * scale + offset
        if len(vertices) < 4 or np.linalg.matrix_rank(vertices - vertices.mean(axis=0)) < 3:
            skipped_faces += len(chunk.faces)
            continue
        hull = trimesh.convex.convex_hull(vertices)
        if hull.volume < 1e-12:
            skipped_faces += len(chunk.faces)
            continue
        parts.append(hull)
    if not parts:
        raise ValueError(f'No volumetric collision mesh for {asset_id}')
    volume = sum(part.volume for part in parts)
    centers = [part.center_mass for part in parts]
    com = sum(part.volume * center for part, center in zip(parts, centers)) / volume
    inertia = np.zeros((3,3))
    density = mass / volume
    for i, (part, center) in enumerate(zip(parts, centers)):
        part.export(meshes/f'collision_{i:02d}.stl')
        delta = center - com
        inertia += part.moment_inertia * density + part.volume * density * (
            np.dot(delta,delta) * np.eye(3) - np.outer(delta,delta))
    if np.linalg.eigvalsh(inertia).min() <= 0:
        raise ValueError(f'Invalid inertia for {name}')

    sdf = ET.Element('sdf', version='1.9')
    model = sub(sdf,'model',name=name)
    sub(model,'static','false')
    link = sub(model,'link',name='body')
    inertial = sub(link,'inertial')
    sub(inertial,'pose', nums([*com,0,0,0]))
    sub(inertial,'mass',mass)
    tensor = sub(inertial,'inertia')
    for key,i,j in [('ixx',0,0),('ixy',0,1),('ixz',0,2),('iyy',1,1),('iyz',1,2),('izz',2,2)]:
        sub(tensor,key,f'{inertia[i,j]:.12g}')
    damping = sub(link,'velocity_decay')
    sub(damping,'linear',.04);sub(damping,'angular',.04)
    visual = sub(link,'visual',name='textured_visual')
    sub(visual,'pose',nums([*offset,0,0,0]))
    mesh = sub(sub(visual,'geometry'),'mesh')
    sub(mesh,'uri',f'model://{name}/meshes/visual.obj')
    sub(mesh,'scale',nums([scale]*3))
    for i,part in enumerate(parts):
        col = sub(link,'collision',name=f'convex_{i:02d}')
        mesh = sub(sub(col,'geometry'),'mesh')
        sub(mesh,'uri',f'model://{name}/meshes/collision_{i:02d}.stl')
        surface = sub(col,'surface')
        friction = sub(sub(surface,'friction'),'ode')
        sub(friction,'mu',.45);sub(friction,'mu2',.45)
        bounce = sub(surface,'bounce')
        sub(bounce,'restitution_coefficient',0)
    write_xml(sdf,target/'model.sdf')
    config=ET.Element('model')
    sub(config,'name',name);sub(config,'version','1.0')
    sub(config,'sdf','model.sdf',version='1.9')
    author=sub(config,'author');sub(author,'name','ManiSkill / YCB; Gazebo conversion by this project')
    sub(config,'description',label+'; CC BY-NC 4.0 asset; dynamic convex collision model.')
    write_xml(config,target/'model.config')
    record = {
        'asset_id':asset_id,'model_name':name,'label':label,
        'dataset':'ManiSkill2 YCB','source_url':URL,'archive_sha256':ARCHIVE_SHA256,
        'license':'CC-BY-NC-4.0','scale':scale,'mass_kg':mass,
        'mass_note':'Approximate interaction mass chosen for simulation; not calibrated real object mass.',
        'bounds':[list(map(float,lower+offset)),list(map(float,upper+offset))],
        'size_m':list(map(float,upper-lower)),'origin':'XY centered; lowest mesh/collision point is local Z=0',
        'center_of_mass_m':list(map(float,com)),
        'source_mesh_offset_m':list(map(float,offset)),
        'collision_parts':len(parts),'collision_faces':sum(len(p.faces) for p in parts),
        'skipped_degenerate_faces':skipped_faces,
        'conversion':'Original visual OBJ/MTL/PNG retained; visual.obj adds generated normals for Ogre2 compatibility, retaining UVs with uniquely named materials/textures. Each connected collision PLY part is convex-hulled and exported separately as STL. Inertia from the compound convex geometry normalized to nominal mass. Oversized variant scales all geometry by 2.',
        'source_file_sha256':hashes,
    }
    (target/'provenance.json').write_text(json.dumps(record,indent=2)+'\n')
    license_path=output/'assets/licenses/CC-BY-NC-4.0.txt'
    if license_path.exists():shutil.copyfile(license_path,target/'LICENSE.txt')
    (target/'ATTRIBUTION.md').write_text(
        '# Asset attribution\n\n'
        f'{label} (`{asset_id}`), YCB objects distributed through the ManiSkill2 asset collection.\n\n'
        '- Original dataset: https://www.ycbbenchmarks.com/\n'
        '- ManiSkill asset distribution: '+URL+'\n'
        '- Upstream asset license statement: https://github.com/mani-skill/ManiSkill#license\n'
        '- Asset license: CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/).\n'
        '- Object brand artwork remains owned by its respective owner; no endorsement is implied.\n\n'
        'Changes: Gazebo SDF wrapping, bottom-centering, generated vertex normals, collision PLY to separate convex STL parts, '
        'approximate mass/friction/inertia. See provenance.json for hashes, scale and details. '
        'The oversized box is intentionally 2x linear scale for rover contact.\n')
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--site',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    output=args.site.resolve()
    cache=output.parent/'.runtime/maniskill-cache'
    archive=args.archive or cache/'mani_skill2_ycb.zip'
    if not archive.exists():
        archive.parent.mkdir(parents=True,exist_ok=True)
        urllib.request.urlretrieve(URL,archive)
    if digest(archive)!=ARCHIVE_SHA256:
        raise ValueError('Archive checksum does not match the pinned official ManiSkill registry')
    with zipfile.ZipFile(archive) as source:
        records=[convert(source,output,*row) for row in SELECTION]
    (output/'assets').mkdir(exist_ok=True)
    manifest={'source_url':URL,'archive_sha256':ARCHIVE_SHA256,
              'models':records,'license':'CC-BY-NC-4.0',
              'tool_versions':{'trimesh':trimesh.__version__,'numpy':np.__version__}}
    (output/'assets/ycb_models.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps([{'model':r['model_name'],'size_m':r['size_m'],'collision_parts':r['collision_parts']} for r in records],indent=2))


if __name__=='__main__':main()
