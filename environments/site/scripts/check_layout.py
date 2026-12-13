#!/usr/bin/env python3
"""Check car-clearance connectivity using generated collision footprints.

This conservative 2-D check inflates all obstacles by a circular robot radius.
It complements SDF validation; it is not a dynamics or path-planner test.
"""
import argparse
from collections import deque
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layout', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'config/layout.json')
    parser.add_argument('--radius', type=float, default=0.40)
    parser.add_argument('--resolution', type=float, default=0.15)
    args = parser.parse_args()
    if args.radius <= 0 or args.resolution <= 0:
        parser.error('radius and resolution must be positive')
    data = json.loads(args.layout.read_text())
    width, height = data['size']
    step, radius = args.resolution, args.radius
    nx, ny = math.floor(width / step) + 1, math.floor(height / step) + 1
    occupied = set()
    for obstacle in data['obstacles']:
        # Car top including lidar is below 0.8 m; lintels are passable.
        if obstacle['z_min'] >= 0.8 or obstacle['z_max'] <= 0.08:
            continue
        x0, y0, x1, y1 = obstacle['bounds']
        for i in range(max(0, math.ceil((x0-radius+width/2)/step)),
                       min(nx, math.floor((x1+radius+width/2)/step)+1)):
            for j in range(max(0, math.ceil((y0-radius+height/2)/step)),
                           min(ny, math.floor((y1+radius+height/2)/step)+1)):
                occupied.add((i, j))

    def cell(x, y):
        return round((x+width/2)/step), round((y+height/2)/step)

    start = cell(data['spawn']['x'], data['spawn']['y'])
    assert start not in occupied, 'Spawn footprint intersects an obstacle'
    seen, queue = {start}, deque([start])
    while queue:
        i, j = queue.popleft()
        for di, dj in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            new = (i+di, j+dj)
            if (0 <= new[0] < nx and 0 <= new[1] < ny
                    and new not in occupied and new not in seen):
                seen.add(new)
                queue.append(new)
    failures = []
    for room in data['rooms']:
        reachable = cell(*room['waypoint']) in seen
        print(f'{"PASS" if reachable else "FAIL"} {room["label"]}: {room["waypoint"]}')
        if not reachable:
            failures.append(room['id'])
    assert not failures, f'Unreachable room waypoints: {failures}'
    print(f'All {len(data["rooms"])} room waypoints are reachable from spawn with '
          f'{radius:.2f} m robot radius at {step:.2f} m grid resolution.')


if __name__ == '__main__':
    main()
