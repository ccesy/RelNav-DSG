"""Kill only isolated test workers. Exercise real SQLite/PNG recovery with fake motion."""
import csv
import datetime
import errno
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

from test_patrol import patrol, _make_five_point_route, _dummy_rgb

CASES = ['before_send', 'sent', 'executing', 'arrived', 'renamed', 'committed']
route = patrol.load_patrol_route(_make_five_point_route())
slot = patrol.scheduled_slot_for(route, datetime.datetime(2026, 12, 17, 14, tzinfo=datetime.timezone.utc))


def exercise(root, crash=None, disk_full=False):
    def interrupt(stage):
        if stage == crash:
            os.kill(os.getpid(), signal.SIGKILL)

    def publish(cmd):
        interrupt('before_send')
        sent.append(cmd)
        interrupt('sent')

    def rename(src, dest):
        if disk_full:
            raise OSError(errno.ENOSPC, 'injected ENOSPC')
        replace(src, dest)
        if str(dest).endswith('.png'):
            interrupt('renamed')

    start = time.perf_counter()
    sent = []
    settled = False
    replace = os.replace
    ledger = patrol.PatrolLedger(root / 'patrol.sqlite3')
    run = ledger.ensure_mission_run(route, slot)
    session = 1 if crash else 2
    engine = patrol.PatrolEngine(
        route=route, run_id=run, ledger=ledger, evidence_dir=root, dispatch_fn=publish,
        settled_fn=lambda: settled, pose_lookup_fn=lambda stamp: pose, frame_fn=lambda: frame)
    if ledger.open_attempts(run):
        assert not engine.reconcile_after_restart(1.) and not sent
    settled = True
    assert engine.reconcile_after_restart(2.)
    assert not sent and not ledger.open_attempts(run)
    latency = (time.perf_counter() - start) * 1000
    resume = engine.current_visit_index
    for i in range(resume, 5):
        cp = route.checkpoints[i]
        pose = (cp.x_m, cp.y_m, cp.z_m, cp.yaw_rad)
        t = 10 + i * 2
        ns = t * 10**9
        def tick(now):
            engine.on_localization(patrol.LocalizationSnapshot(
                session, route.map_version, route.floor_id, patrol.STATE_TRACKING, True, now), now)
            engine.step(now, int(now * 1e9))
        tick(t)
        cmd = sent[-1]
        assert cmd.session_id == session and cmd.visit_index == i
        for state, stage in [(patrol.STATUS_EXECUTING, 'executing'), (patrol.STATUS_GOAL_REACHED, 'arrived')]:
            engine.on_execution_status(patrol.ExecutionEvent(
                cmd.request_id, session, route.map_version, state), t, ns)
            interrupt(stage)
        frame = patrol.CameraFrame(ns + 900000000, 32, 24, _dummy_rgb(i))
        with patch.object(os, 'replace', rename), patch.object(engine, '_advance_visit',
                side_effect=lambda _: interrupt('committed')) if crash == 'committed' else patch.object(
                    engine, '_advance_visit', wraps=engine._advance_visit):
            tick(t+1)
        if disk_full:
            record = ledger.list_evidence(run)[0]
            assert record['outcome'] == 'FAILED_DISK_IO' and not record['verified']
            ledger.close()
            return
    evidence = ledger.list_evidence(run)
    assert len(evidence) == 5 and engine.is_finished
    assert len(list((root/run).glob('*.png'))) == 5
    assert not list((root/run).glob('*.partial'))
    for i, row in evidence.items():
        assert row['verified'] and row['checkpoint_id'] == route.checkpoints[i].checkpoint_id
        assert hashlib.sha256(Path(row['photo_path']).read_bytes()).hexdigest() == row['photo_sha256']
    ledger.close()
    return resume, sent[0].request_id, round(latency, 3)


def test_stationary():
    window = patrol.StationaryWindow(1_000_000_000)
    for i in range(12):
        stamp = 1_000_000_000 + i*100_000_000
        window.observe(stamp, stamp, i*.1, .02 if i < 5 else .019, 0.)
        assert window.settled(i*.1, stamp) == (i >= 8)
    assert not window.settled(1.5, stamp)
    window.observe(stamp, stamp, 1.51, 0., 0.)
    assert not window.settled(1.51, stamp)


if __name__ == '__main__':
    if len(sys.argv) == 3:
        exercise(Path(sys.argv[1]), sys.argv[2])
    else:
        test_stationary()
        writer = csv.writer(sys.stdout, lineterminator='\n')
        writer.writerow(['phase', 'resume_visit_zero_based', 'next_request', 'reconcile_ms', 'photos', 'operator_actions'])
        for case in CASES:
            with tempfile.TemporaryDirectory() as directory:
                result = subprocess.run([sys.executable, __file__, directory, case], timeout=10)
                assert result.returncode == -signal.SIGKILL
                visit, req, elapsed = exercise(Path(directory))
                assert visit == int(case in ('renamed', 'committed')) and req > 1
                writer.writerow([case, visit, req, elapsed, 5, 0])
        with tempfile.TemporaryDirectory() as directory:
            exercise(Path(directory), disk_full=True)
        print('Stationary window and injected photo ENOSPC passed', file=sys.stderr)
