#!/usr/bin/env python3
"""Unit tests for Stage 5 & 6 offline 5-point patrol engine and power-loss SQLite ledger."""

from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "src" / "relnav_bringup" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import patrol  # noqa: E402


def _make_five_point_route(map_version: str = "20261217_v1", floor_id: str = "F1") -> dict:
    return {
        "route_id": "building_a_night",
        "revision": 3,
        "map_version": map_version,
        "floor_id": floor_id,
        "scheduled_local_time": "2026-12-17T22:00:00+08:00",
        "timezone": "Asia/Shanghai",
        "checkpoints": [
            {
                "checkpoint_id": f"cp_{idx + 1}",
                "position_map": [float(idx * 3.0), 0.5, 0.0],
                "yaw_rad": 0.0,
                "dwell_s": 0.5,
                "require_photo": True,
                "xy_tolerance_m": 0.30,
                "yaw_tolerance_rad": 0.261799,
            }
            for idx in range(5)
        ],
    }


def _dummy_rgb(seed_byte: int, width: int = 32, height: int = 24) -> bytes:
    return bytes(((seed_byte + i * 7) & 0xFF) for i in range(width * height * 3))


class PatrolEngineTest(unittest.TestCase):
    def test_atlas_destination_and_ambiguous_hold(self):
        data = _make_five_point_route()
        data["checkpoints"][0].update(floor_id="F2", submap_id="F2_main")
        route = patrol.load_patrol_route(data)
        self.assertFalse(route.accepts_floor("F3"))
        self.assertTrue(route.accepts_floor("F2"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = patrol.PatrolLedger(root / "db")
            self.addCleanup(ledger.close)
            sent = []
            engine = patrol.PatrolEngine(
                route=route, ledger=ledger, evidence_dir=root,
                run_id=ledger.ensure_mission_run(route, "2026-12-17T22:00"),
                dispatch_fn=sent.append, pose_lookup_fn=lambda _: None,
                settled_fn=lambda: True, frame_fn=lambda: None)
            for i, state in enumerate([patrol.STATE_AMBIGUOUS, patrol.STATE_TRACKING]):
                t = 100. + i
                engine.on_localization(patrol.LocalizationSnapshot(
                    11, route.map_version, "F1", state, bool(i), t), mono_s=t)
                engine.step(t, int(t*1e9))
                self.assertEqual(len(sent), i)
            self.assertEqual((sent[0].floor_id, sent[0].submap_id), ("F1", "F2_main"))

    def test_views_retry_and_z(self):
        data = _make_five_point_route()
        data['checkpoints'] = [dict(checkpoint_id='single', position_map=[1., 0., 0.],
                                    observation_yaws_rad=[.5, 1.], dwell_s=0)]
        route = patrol.load_patrol_route(data)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = patrol.PatrolLedger(root/'ledger')
            self.addCleanup(ledger.close)
            sent = []
            run = ledger.ensure_mission_run(route, 'slot')
            engine = patrol.PatrolEngine(route=route, ledger=ledger, run_id=run, evidence_dir=root,
                dispatch_fn=sent.append, pose_lookup_fn=lambda _: (1., 0., 0., sent[-1].yaw_rad),
                settled_fn=lambda: True, frame_fn=lambda: patrol.CameraFrame(
                    101000000000+len(sent), 32, 24, _dummy_rgb(5)))
            self.assertFalse(engine._pose_within_checkpoint(route.checkpoints[0], (1., 0., 3., 0.)))
            engine.on_localization(patrol.LocalizationSnapshot(11, route.map_version, 'F1',
                patrol.STATE_TRACKING, True, 101.), mono_s=1.)
            for i, status in enumerate([patrol.STATUS_TIMEOUT, patrol.STATUS_GOAL_REACHED,
                                        patrol.STATUS_GOAL_REACHED]):
                engine.step(1., 101000000000)
                self.assertEqual(len(sent), i+1)
                engine.on_execution_status(patrol.ExecutionEvent(sent[-1].request_id, 11,
                    route.map_version, status), 1., 101000000000)
                if i:
                    engine.step(1., 101000000000)
            self.assertEqual([g.yaw_rad for g in sent], [.5, .5, 1.])
            self.assertTrue(engine.is_finished)
            self.assertEqual(len(list((root/run).glob('*.png'))), 2)
            self.assertTrue(ledger.list_evidence(run)[0]['verified'])

    def test_calendar_slot_and_restart_without_open_attempt(self) -> None:
        payload = _make_five_point_route()
        at = dt.datetime(2026, 12, 17, 14, tzinfo=dt.timezone.utc)
        for schedule in ("22:00:00", "2026-12-17T22:00:00+08:00"):
            route = patrol.load_patrol_route(dict(payload, scheduled_local_time=schedule))
            self.assertIsNone(patrol.scheduled_slot_for(route, at - dt.timedelta(seconds=1)))
            slot = patrol.scheduled_slot_for(route, at)
            self.assertEqual(slot, "2026-12-17T22:00:00+08:00")
            self.assertEqual(patrol.scheduled_slot_for(route, at + dt.timedelta(minutes=3)), slot)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = patrol.PatrolLedger(root / "db")
            run = ledger.ensure_mission_run(route, slot)
            ledger.close()
            ledger = patrol.PatrolLedger(root / "db")
            self.addCleanup(ledger.close)
            key = (route.route_id, route.revision, route.map_version)
            self.assertEqual(ledger.find_unfinished_run(*key), run)
            self.assertIsNone(ledger.find_unfinished_run(route.route_id, route.revision, "other"))
            engine = patrol.PatrolEngine(
                route=route, ledger=ledger, evidence_dir=root, run_id=run,
                dispatch_fn=self.fail, pose_lookup_fn=lambda _: None,
                settled_fn=lambda: True, frame_fn=lambda: None,
            )
            partial = engine.run_evidence_dir / "photo.png.partial"
            partial.write_bytes(b"incomplete")
            engine.step(1.0, 0)
            self.assertFalse(partial.exists())
            ledger.finish_mission_run(run, "COMPLETED", "", 2.0)
            self.assertIsNone(ledger.find_unfinished_run(*key))
            self.assertEqual(ledger.ensure_mission_run(route, slot), run)
            next_run = ledger.ensure_mission_run(route, "2026-12-18T22:00:00+08:00")
            req = ledger.allocate_request_id()
            ledger.record_nav_attempt(
                request_id=req, run_id=next_run, visit_index=0, checkpoint_id="cp_1", attempt=1,
                action_type=patrol.ACTION_GOTO_PLACE, session_id=12,
                map_version=route.map_version, sent_at_s=3.0,
            )
            ledger.stop_for_map_change(next_run, 4.0)
            self.assertIsNone(ledger.find_unfinished_run(*key))
            self.assertFalse(ledger.open_attempts(next_run))

    def test_five_point_closed_loop_with_disambiguation_and_replan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            route_path = root / "route.json"
            route_path.write_text(json.dumps(_make_five_point_route()), encoding="utf-8")

            route = patrol.load_patrol_route(route_path)
            self.assertEqual(len(route.checkpoints), 5)

            # Same scheduled trigger key must be idempotent (only one run created).
            ledger = patrol.PatrolLedger(root / "patrol.sqlite3")
            run_id_1 = ledger.ensure_mission_run(route, scheduled_slot="2026-12-17T22:00")
            run_id_2 = ledger.ensure_mission_run(route, scheduled_slot="2026-12-17T22:00")
            self.assertEqual(run_id_1, run_id_2)

            dispatched: list[patrol.GoalCommand] = []
            current_pose = [0.0, 0.0, 0.0, 0.0]
            settled = True
            latest_frame: patrol.CameraFrame | None = None

            engine = patrol.PatrolEngine(
                route=route,
                ledger=ledger,
                evidence_dir=root / "evidence",
                run_id=run_id_1,
                dispatch_fn=lambda cmd: dispatched.append(cmd),
                pose_lookup_fn=lambda stamp_ns: tuple(current_pose),
                settled_fn=lambda: settled,
                frame_fn=lambda: latest_frame,
                max_blockage_replans=3, max_disambig_attempts=3,
            )

            # 1) Cold-start STATE_AMBIGUOUS -> triggers bounded ACTION_DISAMBIGUATE_ODOM first.
            engine.on_localization(
                patrol.LocalizationSnapshot(
                    session_id=11,
                    map_version="20261217_v1",
                    floor_id="F1",
                    state=patrol.STATE_AMBIGUOUS,
                    valid=False,
                    stamp_s=100.0,
                ),
                mono_s=10.0,
            )
            engine.step(mono_s=10.0, ros_now_ns=100_000_000_000)
            self.assertEqual(len(dispatched), 1)
            self.assertEqual(dispatched[0].action_type, patrol.ACTION_DISAMBIGUATE_ODOM)
            req_disambig = dispatched[0].request_id

            engine.on_execution_status(
                patrol.ExecutionEvent(
                    request_id=req_disambig,
                    session_id=11,
                    map_version="20261217_v1",
                    status=patrol.STATUS_SUBGOAL_REACHED,
                    detail="disambiguated",
                ),
                mono_s=11.0,
                ros_now_ns=101_000_000_000,
            )

            # 2) Localization becomes STATE_TRACKING & valid -> dispatches cp_1 with new request_id.
            engine.on_localization(
                patrol.LocalizationSnapshot(
                    session_id=11,
                    map_version="20261217_v1",
                    floor_id="F1",
                    state=patrol.STATE_TRACKING,
                    valid=True,
                    stamp_s=101.2,
                ),
                mono_s=11.2,
            )
            engine.step(mono_s=11.2, ros_now_ns=101_200_000_000)
            self.assertEqual(len(dispatched), 2)
            self.assertEqual(dispatched[1].action_type, patrol.ACTION_GOTO_PLACE)
            self.assertGreater(dispatched[1].request_id, req_disambig)

            # Complete all 5 checkpoints; inject one STATUS_TOPO_BLOCKED on cp_2 to test replanning.
            mono = 12.0
            ros_ns = 102_000_000_000
            for idx, cp in enumerate(route.checkpoints):
                active_cmd = dispatched[-1]
                self.assertEqual(active_cmd.checkpoint_id, cp.checkpoint_id)
                if idx == 1:
                    # Stale session message must be ignored.
                    engine.on_execution_status(
                        patrol.ExecutionEvent(
                            request_id=active_cmd.request_id,
                            session_id=9,
                            map_version="20261217_v1",
                            status=patrol.STATUS_TOPO_BLOCKED,
                            detail="stale session",
                        ),
                        mono_s=mono,
                        ros_now_ns=ros_ns,
                    )
                    self.assertEqual(dispatched[-1].request_id, active_cmd.request_id)

                    # Matching blockage -> allocates strictly new request_id for same checkpoint!
                    engine.on_execution_status(
                        patrol.ExecutionEvent(
                            request_id=active_cmd.request_id,
                            session_id=11,
                            map_version="20261217_v1",
                            status=patrol.STATUS_TOPO_BLOCKED,
                            detail="corridor blocked",
                        ),
                        mono_s=mono,
                        ros_now_ns=ros_ns,
                    )
                    mono += 0.2
                    ros_ns += 200_000_000
                    engine.on_localization(
                        patrol.LocalizationSnapshot(
                            session_id=11,
                            map_version="20261217_v1",
                            floor_id="F1",
                            state=patrol.STATE_TRACKING,
                            valid=True,
                            stamp_s=ros_ns * 1e-9,
                        ),
                        mono_s=mono,
                    )
                    engine.step(mono_s=mono, ros_now_ns=ros_ns)
                    self.assertGreater(dispatched[-1].request_id, active_cmd.request_id)
                    self.assertEqual(dispatched[-1].checkpoint_id, cp.checkpoint_id)
                    active_cmd = dispatched[-1]

                # Arrive at checkpoint pose
                current_pose[:] = [cp.x_m + 0.05, cp.y_m - 0.04, cp.z_m, cp.yaw_rad + 0.03]
                # Pre-arrival old frame must NOT be accepted for evidence!
                latest_frame = patrol.CameraFrame(
                    stamp_ns=ros_ns - 50_000_000,
                    width=32,
                    height=24,
                    rgb_bytes=_dummy_rgb(idx + 1),
                )
                engine.on_execution_status(
                    patrol.ExecutionEvent(
                        request_id=active_cmd.request_id,
                        session_id=11,
                        map_version="20261217_v1",
                        status=patrol.STATUS_GOAL_REACHED,
                        detail="goal reached",
                    ),
                    mono_s=mono,
                    ros_now_ns=ros_ns,
                )
                # Before dwell completes, no evidence committed yet
                engine.step(mono_s=mono + 0.2, ros_now_ns=ros_ns + 200_000_000)
                # Provide fresh post-arrival frame and finish dwell
                latest_frame = patrol.CameraFrame(
                    stamp_ns=ros_ns + 600_000_000,
                    width=32,
                    height=24,
                    rgb_bytes=_dummy_rgb(100 + idx),
                )
                mono += 0.7
                ros_ns += 700_000_000
                engine.on_localization(
                    patrol.LocalizationSnapshot(
                        session_id=11,
                        map_version="20261217_v1",
                        floor_id="F1",
                        state=patrol.STATE_TRACKING,
                        valid=True,
                        stamp_s=ros_ns * 1e-9,
                    ),
                    mono_s=mono,
                )
                engine.step(mono_s=mono, ros_now_ns=ros_ns)
                mono += 0.2
                ros_ns += 200_000_000
                engine.on_localization(
                    patrol.LocalizationSnapshot(
                        session_id=11,
                        map_version="20261217_v1",
                        floor_id="F1",
                        state=patrol.STATE_TRACKING,
                        valid=True,
                        stamp_s=ros_ns * 1e-9,
                    ),
                    mono_s=mono,
                )
                engine.step(mono_s=mono, ros_now_ns=ros_ns)

            self.assertTrue(engine.is_finished)
            report = engine.generate_report()
            self.assertEqual(report["planned_count"], 5)
            self.assertEqual(report["arrived_count"], 5)
            self.assertEqual(report["qualified_photo_count"], 5)
            self.assertTrue(report["all_five_succeeded"])
            self.assertTrue(report["zero_takeover"])
            self.assertTrue((root / "evidence" / run_id_1 / "report.json").is_file())
            self.assertTrue((root / "evidence" / run_id_1 / "report.md").is_file())

    def test_bounded_replan_limit_and_approved_skip_accounting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            route = patrol.load_patrol_route(_make_five_point_route())
            ledger = patrol.PatrolLedger(root / "patrol.sqlite3")
            run_id = ledger.ensure_mission_run(route, scheduled_slot="2026-12-18T22:00")
            dispatched: list[patrol.GoalCommand] = []

            engine = patrol.PatrolEngine(
                route=route,
                ledger=ledger,
                evidence_dir=root / "evidence",
                run_id=run_id,
                dispatch_fn=lambda cmd: dispatched.append(cmd),
                pose_lookup_fn=lambda stamp_ns: (0.0, 0.5, 0.0, 0.0),
                settled_fn=lambda: True,
                frame_fn=lambda: patrol.CameraFrame(
                    stamp_ns=500_000_000_000, width=16, height=16, rgb_bytes=_dummy_rgb(7, 16, 16)
                ),
                max_blockage_replans=2,
            )
            loc = patrol.LocalizationSnapshot(
                session_id=3,
                map_version="20261217_v1",
                floor_id="F1",
                state=patrol.STATE_TRACKING,
                valid=True,
                stamp_s=200.0,
            )
            engine.on_localization(loc, mono_s=1.0)
            engine.step(mono_s=1.0, ros_now_ns=200_000_000_000)

            # Fail cp_1 with 1 initial + 2 replans = 3 total blocked attempts -> marks FAILED_BLOCKED
            for step_idx in range(3):
                cmd = dispatched[-1]
                self.assertEqual(cmd.checkpoint_id, "cp_1")
                engine.on_execution_status(
                    patrol.ExecutionEvent(
                        request_id=cmd.request_id,
                        session_id=3,
                        map_version="20261217_v1",
                        status=patrol.STATUS_TOPO_BLOCKED,
                        detail=f"blocked_{step_idx}",
                    ),
                    mono_s=2.0 + step_idx,
                    ros_now_ns=201_000_000_000 + step_idx * 1_000_000_000,
                )
                loc = patrol.LocalizationSnapshot(
                    session_id=3,
                    map_version="20261217_v1",
                    floor_id="F1",
                    state=patrol.STATE_TRACKING,
                    valid=True,
                    stamp_s=201.5 + step_idx,
                )
                engine.on_localization(loc, mono_s=2.5 + step_idx)
                engine.step(
                    mono_s=2.5 + step_idx,
                    ros_now_ns=201_500_000_000 + step_idx * 1_000_000_000,
                )

            # Engine should now be on visit_index == 1 (cp_2); test pause/takeover & approved skip!
            self.assertEqual(engine.current_visit_index, 1)
            engine.takeover("manual safety check", mono_s=10.0)
            count_before = len(dispatched)
            engine.step(mono_s=10.5, ros_now_ns=210_500_000_000)
            self.assertEqual(len(dispatched), count_before)  # No dispatch while taken over!

            # Operator approves skipping cp_2..cp_5 -> skip must NOT count as arrived!
            engine.release_takeover("resume autonomous", mono_s=11.0)
            for v_idx in range(1, 5):
                engine.approve_skip(v_idx, f"skip_{v_idx}", mono_s=12.0 + v_idx)

            self.assertTrue(engine.is_finished)
            report = engine.generate_report()
            self.assertEqual(report["planned_count"], 5)
            self.assertEqual(report["arrived_count"], 0)
            self.assertEqual(report["failed_count"], 1)
            self.assertEqual(report["skipped_approved_count"], 4)
            self.assertEqual(report["takeover_count"], 1)
            self.assertFalse(report["all_five_succeeded"])
            self.assertFalse(report["zero_takeover"])

    def test_power_loss_reconciliation_all_crash_points(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "patrol.sqlite3"
            ev_dir = root / "evidence"
            route = patrol.load_patrol_route(_make_five_point_route())

            ledger = patrol.PatrolLedger(db_path)
            run_id = ledger.ensure_mission_run(route, scheduled_slot="2026-12-19T22:00")
            run_ev_dir = ev_dir / run_id
            run_ev_dir.mkdir(parents=True, exist_ok=True)

            # Visit 0 (cp_1): committed in DB, BUT photo deleted from disk -> must flag ANOMALY_REVIEW!
            req0 = ledger.allocate_request_id()
            ledger.record_nav_attempt(
                request_id=req0,
                run_id=run_id,
                visit_index=0,
                checkpoint_id="cp_1",
                attempt=1,
                action_type=patrol.ACTION_GOTO_PLACE,
                session_id=5,
                map_version=route.map_version,
                sent_at_s=10.0,
            )
            missing_photo = run_ev_dir / f"v00_cp_1_req{req0}.png"
            ledger.commit_checkpoint_evidence(
                run_id=run_id,
                visit_index=0,
                checkpoint_id="cp_1",
                request_id=req0,
                map_version=route.map_version,
                floor_id=route.floor_id,
                outcome="ARRIVED_CAPTURED",
                capture_stamp_ns=110_000_000_000,
                pose=(0.0, 0.5, 0.0, 0.0),
                photo_path=str(missing_photo),
                photo_sha256="deadbeef",
                verified=True,
                detail="ok",
                committed_at_s=12.0,
            )

            # Visit 1 (cp_2): finalized PNG + meta sidecar exist on disk, crash occurred BEFORE DB commit!
            req1 = ledger.allocate_request_id()
            ledger.record_nav_attempt(
                request_id=req1,
                run_id=run_id,
                visit_index=1,
                checkpoint_id="cp_2",
                attempt=1,
                action_type=patrol.ACTION_GOTO_PLACE,
                session_id=5,
                map_version=route.map_version,
                sent_at_s=20.0,
            )
            png_bytes = patrol.encode_rgb_png(16, 16, _dummy_rgb(42, 16, 16))
            sha1 = hashlib.sha256(png_bytes).hexdigest()
            final_png_1 = run_ev_dir / f"v01_cp_2_req{req1}.png"
            final_meta_1 = run_ev_dir / f"v01_cp_2_req{req1}.meta.json"
            final_png_1.write_bytes(png_bytes)
            final_meta_1.write_text(
                json.dumps(
                    {
                        "run_id": run_id,
                        "visit_index": 1,
                        "checkpoint_id": "cp_2",
                        "request_id": req1,
                        "session_id": 5,
                        "map_version": route.map_version,
                        "floor_id": route.floor_id,
                        "capture_stamp_ns": 125_000_000_000,
                        "pose_x_m": 3.04,
                        "pose_y_m": 0.48,
                        "pose_z_m": 0.0,
                        "pose_yaw_rad": 0.02,
                        "photo_sha256": sha1,
                    }
                ),
                encoding="utf-8",
            )

            # Visit 2 (cp_3): crash left only a `.png.partial` file and an in-flight nav_attempt!
            req2 = ledger.allocate_request_id()
            ledger.record_nav_attempt(
                request_id=req2,
                run_id=run_id,
                visit_index=2,
                checkpoint_id="cp_3",
                attempt=1,
                action_type=patrol.ACTION_GOTO_PLACE,
                session_id=5,
                map_version=route.map_version,
                sent_at_s=30.0,
            )
            partial_2 = run_ev_dir / f"v02_cp_3_req{req2}.png.partial"
            partial_2.write_bytes(b"incomplete_bytes")
            ledger.close()

            # Simulate process restart with new PatrolLedger + PatrolEngine!
            ledger2 = patrol.PatrolLedger(db_path)
            dispatched2: list[patrol.GoalCommand] = []
            settled = False  # First test that restart refuses to resume while chassis motion is unconfirmed!

            engine2 = patrol.PatrolEngine(
                route=route,
                ledger=ledger2,
                evidence_dir=ev_dir,
                run_id=run_id,
                dispatch_fn=lambda cmd: dispatched2.append(cmd),
                pose_lookup_fn=lambda stamp_ns: (6.0, 0.5, 0.0, 0.0),
                settled_fn=lambda: settled,
                frame_fn=lambda: None,
            )
            # Reconcile requires chassis settled first when an attempt had unknown controller state
            self.assertFalse(engine2.reconcile_after_restart(mono_s=1.0))
            settled = True
            self.assertTrue(engine2.reconcile_after_restart(mono_s=2.0))

            # Verify reconciliation results:
            # - Visit 0 flagged as ANOMALY_REVIEW (missing photo)
            # - Visit 1 backfilled into DB as ARRIVED_CAPTURED without re-driving!
            # - Visit 2 partial file cleaned up, engine resumes at visit_index == 2 with request_id > req2!
            self.assertFalse(partial_2.exists())
            self.assertEqual(engine2.current_visit_index, 2)

            conn = sqlite3.connect(db_path)
            rows = dict(
                conn.execute(
                    "SELECT visit_index, outcome FROM checkpoint_evidence WHERE run_id = ?",
                    (run_id,),
                ).fetchall()
            )
            conn.close()
            self.assertEqual(rows[0], "ANOMALY_REVIEW")
            self.assertEqual(rows[1], "ARRIVED_CAPTURED")
            self.assertNotIn(2, rows)

            # Next dispatch on visit_index == 2 must allocate request_id strictly > req2!
            engine2.on_localization(
                patrol.LocalizationSnapshot(
                    session_id=6,
                    map_version=route.map_version,
                    floor_id=route.floor_id,
                    state=patrol.STATE_TRACKING,
                    valid=True,
                    stamp_s=300.0,
                ),
                mono_s=3.0,
            )
            engine2.step(mono_s=3.0, ros_now_ns=300_000_000_000)
            self.assertEqual(len(dispatched2), 1)
            self.assertEqual(dispatched2[0].checkpoint_id, "cp_3")
            self.assertGreater(dispatched2[0].request_id, req2)
            ledger2.close()

    def test_launch_localization_manifest_binding_resolution(self) -> None:
        launch_path = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "relnav_bringup"
            / "relnav_bringup"
            / "runtime.py"
        )
        source = launch_path.read_text(encoding="utf-8")
        # Extract _resolve_localization_binding without requiring launch_ros outside ROS env.
        ns: dict = {"Path": Path, "json": json}
        fn_src = source.split("def _resolve_localization_binding", 1)[1].split(
            "\ndef build_actions", 1
        )[0]
        exec("def _resolve_localization_binding" + fn_src, ns)  # noqa: S102
        resolve = ns["_resolve_localization_binding"]

        with tempfile.TemporaryDirectory() as tmp:
            pkg_root = Path(tmp) / "maps"
            ver_dir = pkg_root / "versions" / "F1_20261217_v1"
            ver_dir.mkdir(parents=True)
            (ver_dir / "manifest.json").write_text(
                json.dumps({"map_version": "F1_20261217_v1", "floor_id": "F1"}),
                encoding="utf-8",
            )
            (pkg_root / "active_version.json").write_text(
                json.dumps({"active_version": "F1_20261217_v1"}),
                encoding="utf-8",
            )
            self.assertEqual(
                resolve(str(pkg_root), "", ""),
                ("F1_20261217_v1", "F1"),
            )
            self.assertEqual(
                resolve(str(ver_dir), "F1_20261217_v1", "F1"),
                ("F1_20261217_v1", "F1"),
            )
            with self.assertRaises(ValueError):
                resolve(str(pkg_root), "WRONG_VER", "F1")

    def test_stale_header_stamp_blocks_dispatch_even_on_fresh_heartbeat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            route = patrol.load_patrol_route(_make_five_point_route())
            ledger = patrol.PatrolLedger(root / "patrol.sqlite3")
            run_id = ledger.ensure_mission_run(route, scheduled_slot="2026-12-20T22:00")
            dispatched: list[patrol.GoalCommand] = []
            engine = patrol.PatrolEngine(
                route=route,
                ledger=ledger,
                evidence_dir=root / "evidence",
                run_id=run_id,
                dispatch_fn=lambda cmd: dispatched.append(cmd),
                pose_lookup_fn=lambda stamp_ns: (0.0, 0.5, 0.0, 0.0),
                settled_fn=lambda: True,
                frame_fn=lambda: None,
            )
            # Heartbeat arrived at mono_s=5.0, but msg.header.stamp (stamp_s=98.0) is 2.0 s older than ros_now=100.0s!
            engine.on_localization(
                patrol.LocalizationSnapshot(
                    session_id=12,
                    map_version=route.map_version,
                    floor_id=route.floor_id,
                    state=patrol.STATE_TRACKING,
                    valid=True,
                    stamp_s=98.0,
                ),
                mono_s=5.0,
            )
            engine.step(mono_s=5.05, ros_now_ns=100_000_000_000)
            self.assertEqual(len(dispatched), 0)
            ledger.close()


if __name__ == "__main__":
    unittest.main()
