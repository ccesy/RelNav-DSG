"""Verify the three local source packages and the read-only simulator inputs."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
freeze = json.loads((root / 'recovery/freeze.json').read_text())
release = os.environ.get('RELNAV_SIM_ROOT')
environment = Path(release).resolve() if release else root.parent / 'environments'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree(path):
    return {str(p.relative_to(path)): digest(p) for p in path.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}


def verify():
    for name, path in [('open_vins', root / '.local/source'),
                       ('config', root / 'recovery/config'),
                       ('patch', root / 'recovery/patches')]:
        if tree(path) != freeze[name + '_sha256']:
            raise RuntimeError(f'{name} tree changed')
    resources = freeze['resources_sha256'].copy()
    if release:
        ref = '6eaa2b142efc52cafcd4285e5756f62f443f4680'
        actual = subprocess.check_output(['git', '-C', str(environment), 'rev-parse', 'HEAD'], text=True).strip()
        changes = subprocess.check_output(
            ['git', '-C', str(environment), 'status', '--porcelain', '--', '.'], text=True)
        if actual != ref or changes:
            raise RuntimeError('Expected the unmodified pinned simulation release')
        # This release adds an optional world selector; the baseline still uses its standard world.
        resources['install/indoor_bringup/share/indoor_bringup/launch/simulation.launch.py'] = (
            '7aac0d67251c8c6396ff95bb6c015eaedfe9c083db693e1511703a830afc485c')
    for directory, entries in [(root, freeze['root_files_sha256']), (environment, resources)]:
        for name, expected in entries.items():
            if digest(directory / name) != expected:
                raise RuntimeError(f'resource changed: {name}')
    for name, expected in freeze['resource_trees'].items():
        content = json.dumps(tree(environment / name), sort_keys=True).encode()
        if hashlib.sha256(content).hexdigest() != expected:
            raise RuntimeError(f'resource tree changed: {name}')
    print('Verified source packages, patch, configuration and simulator resources.')


if __name__ == '__main__':
    verify()
