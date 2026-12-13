"""Verify coverage, timestamps and finite SE(3) poses using input timestamps only."""
import csv
import math
from pathlib import Path
from sys import argv

root = Path(__file__).absolute().parent
for name in argv[1:]:
    times = list(map(float, (Path(__file__).resolve().parent.parent/'data'/name/'frames.txt').read_text().split()))
    with (root/'results'/f'{name}.status.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(times) > 0
    for t, row in zip(times, rows):
        assert abs(float(row['timestamp'])-t) < 1e-8
        assert row['tracked'] in ('0','1')
    expected = [float(r['timestamp']) for r in rows if r['tracked']=='1']
    tracks = (root/'results'/f'{name}.tum').read_text().splitlines()
    assert len(tracks) == len(expected)
    for t, line in zip(expected, tracks):
        p = list(map(float, line.split()))
        assert len(p)==8 and p[0]==t and all(map(math.isfinite,p))
        assert abs(sum(x*x for x in p[4:])-1) < 1e-6
    print(name, len(tracks), '/', len(times))
