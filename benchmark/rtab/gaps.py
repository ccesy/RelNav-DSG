"""Locate each continuous run of empty poses directly from the status rows."""
import csv
import itertools
from pathlib import Path
from sys import argv

results = Path(__file__).absolute().parent/'results'
for name in argv[1:]:
    with (results/f'{name}.status.csv').open() as f:
        rows = list(csv.DictReader(f))
    with (results/f'{name}.gaps.csv').open('w') as output:
        writer = csv.writer(output)
        writer.writerow(['first_index','last_index','frames','first_lost_s','last_lost_s','recovered_s'])
        for tracked, group in itertools.groupby(enumerate(rows), lambda pair: pair[1]['tracked']):
            if tracked == '1':
                continue
            indices = [i for i,_ in group]
            a,b = indices[0],indices[-1]
            writer.writerow([a,b,len(indices),rows[a]['timestamp'],rows[b]['timestamp'],
                             rows[b+1]['timestamp'] if b+1<len(rows) else ''])
