"""Verify paired poses and summarize the saved RTAB-Map graphs without ground truth."""
import csv
import math
import sqlite3
from pathlib import Path
from sys import argv

benchmark = Path(__file__).resolve().parent.parent
recordings = benchmark / ('new-data' if argv[1:] == ['--slam'] else 'data')


def check_track(path, expected):
    tracks = path.read_text().splitlines()
    assert len(tracks) == len(expected)
    for t, line in zip(expected, tracks):
        p = list(map(float, line.split()))
        assert len(p)==8 and p[0]==t and all(map(math.isfinite,p))
        assert abs(sum(x*x for x in p[4:])-1) < 1e-6


def check_odometry(folder, name, suffix):
    times = list(map(float, (recordings/name/'frames.txt').read_text().split()))
    with (folder/f'{name}.status.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(times) > 0
    for t, row in zip(times, rows):
        assert abs(float(row['timestamp'])-t) < 1e-8
        assert row['tracked'] in ('0','1')
    expected = [float(r['timestamp']) for r in rows if r['tracked']=='1']
    check_track(folder/f'{name}{suffix}', expected)
    print(name, len(expected), '/', len(times))
    return expected


def check_map(path):
    folder, name = path.parent.parent, path.stem
    expected = check_odometry(folder, name, '.odom.tum')
    with (folder/f'{name}.graph.csv').open() as f:
        graph = list(csv.DictReader(f))
    assert [float(r['timestamp']) for r in graph] == expected
    assert all(r['mapped'] in ('0','1') for r in graph)
    mapped = [r for r in graph if r['mapped']=='1']
    check_track(folder/f'{name}.tum', [float(r['timestamp']) for r in mapped])

    db = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    version, ids, poses = db.execute('SELECT version, length(opt_ids), length(opt_poses) FROM Admin').fetchone()
    assert ids and poses
    rgbd = db.execute('''SELECT id,stamp FROM Node JOIN Data USING(id)
                         WHERE length(image)>0 AND length(depth)>0 ORDER BY id''')
    assert list(rgbd) == [(int(r['node_id']),float(r['timestamp'])) for r in mapped]
    # RTAB-Map also saves discarded nodes. Count retained nodes and each undirected edge once.
    nodes, grids = db.execute('''
        SELECT count(*), count(CASE WHEN cell_size>0 AND
            (length(ground_cells)>0 OR length(obstacle_cells)>0) THEN 1 END)
        FROM Node LEFT JOIN Data USING(id) WHERE weight>=0''').fetchone()
    edges = dict(db.execute('''
        SELECT type, count(*) FROM (
            SELECT DISTINCT type, min(from_id,to_id), max(from_id,to_id)
            FROM Link JOIN Node a ON a.id=from_id JOIN Node b ON b.id=to_id
            WHERE a.weight>=0 AND b.weight>=0
        ) GROUP BY type'''))
    db.close()
    return dict(case=name.removesuffix('-1'), mode=folder.name, version=version, mapped=len(mapped),
                nodes=nodes, grid_nodes=grids, neighbor_edges=edges.get(0,0),
                global_edges=edges.get(1,0), spatial_edges=edges.get(2,0),
                optimizer_frames=sum(float(r['optimizer_iterations'])>0 for r in mapped))


if argv[1:] == ['--slam']:
    root = benchmark/'slam_640x480_30fps/rtab'
    names = sorted(p.parent.name for p in recordings.glob('*-1/DONE'))
    if not names:
        raise FileNotFoundError('No completed test inputs under benchmark/new-data')
    records = [check_map(root/mode/'.runtime'/f'{name}.db')
               for mode in ('default','flow') for name in names]
    with (root/'maps.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
else:
    for name in argv[1:]:
        check_odometry(Path(__file__).absolute().parent/'results', name, '.tum')
