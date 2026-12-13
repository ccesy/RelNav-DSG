"""Validate the cached replay against the uncached prefix and inspect duplicate frames."""
from pathlib import Path
import csv
import json
from hashlib import sha256
from summarize import images

root = Path(__file__).parent / 'static'
def read(name):
    with (root / name).open() as f:
        return [r for r in csv.DictReader(f) if r['status']!='warmup']

before = read('uncached_partial.csv')
after = read('matches.csv')
assert len(before) <= len(after) and len(before) >= 1
for a,b in zip(before,after):
    for k in a:
        if k!='latency_ms':
            assert a[k]==b[k], (k,a,b)
stream = images('static',1)
stats=dict(equal_uncached_prefix=len(before),
           uncached_prefix_ms=[float(r['latency_ms']) for r in before],
           observed=len(after),
           unique_observations=len(set(sha256(stream[int(r['test_idx'])]).digest() for r in after)),
           requested=sum(int(r['pose_calls']) for r in after),
           reused=sum(int(r['cache_hits']) for r in after))
stats['inferred']=stats['requested']-stats['reused']
(root/'cache_verification.json').write_text(json.dumps(stats,indent=2)+'\n')
print(stats)
