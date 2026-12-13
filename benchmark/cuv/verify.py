"""Validate TUM exports against frame and IMU times only, independently of tracking accuracy."""
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
for mode in ["stereo", "inertial"]:
    total = valid = count = 0
    for marker in sorted((root.parent / "data").glob("*-1/DONE")):
        source = marker.parent
        prefix = root / "results" / mode / source.name
        stats = json.loads(prefix.with_suffix(".json").read_text())
        frames = np.loadtxt(source / "frames.txt", ndmin=1)
        rows = np.loadtxt(prefix.with_suffix(".tum"), ndmin=2)
        assert len(frames) == stats["input_frames"]
        assert len(rows) == stats["output_poses"] and rows.shape[1] == 8
        assert np.isfinite(rows).all()
        assert np.all(np.diff(rows[:, 0]) > 0)
        np.testing.assert_allclose(np.linalg.norm(rows[:, 4:], axis=1), 1, rtol=1e-8)
        np.testing.assert_array_equal(rows[:, 0], np.delete(frames, stats["failed_indices"]))
        expected = 0
        if mode == "inertial":
            expected = np.count_nonzero(np.loadtxt(source / "imu.txt", usecols=0) <= frames[-1])
        assert stats["imu_used"] == expected
        total += len(frames)
        valid += len(rows)
        count += 1
        print(mode, source.name, len(rows), '/', len(frames))
    assert count > 0
    print(mode, count, 'sequences,', valid, '/', total, 'valid poses')
