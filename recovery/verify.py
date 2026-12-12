"""Verify the three local source packages and the read-only simulator inputs."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
freeze = json.loads((root / 'recovery/freeze.json').read_text())
environment = root.parent / 'environments'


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
    for directory, key in [(root, 'root_files_sha256'), (environment, 'resources_sha256')]:
        for name, expected in freeze[key].items():
            if digest(directory / name) != expected:
                raise RuntimeError(f'resource changed: {name}')
    for name, expected in freeze['resource_trees'].items():
        content = json.dumps(tree(environment / name), sort_keys=True).encode()
        if hashlib.sha256(content).hexdigest() != expected:
            raise RuntimeError(f'resource tree changed: {name}')
    print('Verified source packages, patch, configuration and simulator resources.')


if __name__ == '__main__':
    verify()
