"""Check both CUDA trackers against static textured images (no recorded sequence required)."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np

root = Path(__file__).resolve().parent
with TemporaryDirectory(dir=root) as d:
    p = Path(d)
    (p / 'DONE').touch()
    n = 100
    np.savetxt(p / 'frames.txt', 1 + np.arange(n) / 30)
    t = .95 + np.arange(1700) / 500
    np.savetxt(p / 'imu.txt', np.column_stack([t, np.tile([0, 0, 9.81, 0, 0, 0], (len(t), 1))]))
    x = np.random.default_rng(1).integers(0, 256, (480, 640), dtype='u1')
    for name, shift in [('left', 0), ('right', -6)]:
        with (p / (name + '.bin')).open('wb') as f:
            for _ in range(n):
                np.roll(x, shift, axis=1).tofile(f)
    with subprocess.Popen([str(root / 'run.sh'), d, '--output', d]) as proc:
        detected = False
        while proc.poll() is None and not detected:
            status = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                                              '--format=csv,noheader'], text=True)
            detected = any(line.startswith(str(proc.pid) + ',') for line in status.splitlines())
        assert proc.wait() == 0
        print('GPU process observed:', detected)
    for mode in ['stereo', 'inertial']:
        rows = np.loadtxt(p / mode / (p.name + '.tum'))
        assert rows.shape == (n, 8) and np.isfinite(rows).all()
        print(mode, 'max static translation (m)', np.linalg.norm(rows[:, 1:4], axis=1).max())
