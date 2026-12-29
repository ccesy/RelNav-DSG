#!/usr/bin/env python3
"""Cross-floor autonomous patrol task manager with power-loss safe SQLite ledger."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import struct
import time
from typing import Callable, Sequence
import uuid
from zoneinfo import ZoneInfo
import zlib

# SemanticGoalConstraint action constants
ACTION_GOTO_PLACE = 0
ACTION_EXPLORE_FRONTIER = 1
ACTION_STOP = 2
ACTION_CLARIFY = 3
ACTION_DISAMBIGUATE_ODOM = 4

# LocalizationStatus state constants
STATE_UNINITIALIZED = 0
STATE_AMBIGUOUS = 1
STATE_TRACKING = 2
STATE_LOST = 3
STATE_VIO_DEGRADED = 4

# ExecutionStatus constants
STATUS_IDLE = 0
STATUS_EXECUTING = 1
STATUS_SUBGOAL_REACHED = 2
STATUS_GOAL_REACHED = 3
STATUS_TOPO_BLOCKED = 4
STATUS_SYSTEM_FAULT = 5
STATUS_WAITING_SERVER = 6
STATUS_ACCEPTED = 7
STATUS_REJECTED = 8
STATUS_CANCELING = 9
STATUS_CANCELED = 10
STATUS_TIMEOUT = 11
STATUS_LOCALIZATION_LOST = 12
STATUS_TERRAIN_HAZARD = 13

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _wrap_angle(angle_rad: float) -> float:
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def _png_chunk(chunk_type: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + chunk_type + payload + struct.pack(">I", crc)


def encode_rgb_png(width: int, height: int, rgb_bytes: bytes) -> bytes:
    """Encode packed RGB8 bytes into a valid lossless PNG image using standard library zlib."""
    if width <= 0 or height <= 0:
        raise ValueError("PNG width and height must be positive")
    row_stride = width * 3
    if len(rgb_bytes) != row_stride * height:
        raise ValueError(f"Expected {row_stride * height} RGB bytes, got {len(rgb_bytes)}")
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    scanlines = bytearray()
    for row in range(height):
        scanlines.append(0)  # Filter type 0 (None)
        offset = row * row_stride
        scanlines.extend(rgb_bytes[offset : offset + row_stride])
    idat = zlib.compress(bytes(scanlines), level=6)
    return (
        _PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def verify_png_bytes(png_bytes: bytes) -> tuple[int, int]:
    """Verify PNG signature, chunk CRCs, and decompressed RGB scanline size."""
    if len(png_bytes) < 33 or not png_bytes.startswith(_PNG_SIGNATURE):
        raise ValueError("Invalid PNG signature")
    pos = len(_PNG_SIGNATURE)
    width = height = 0
    idat_parts: list[bytes] = []
    saw_iend = False
    while pos + 8 <= len(png_bytes):
        (length,) = struct.unpack(">I", png_bytes[pos : pos + 4])
        ctype = png_bytes[pos + 4 : pos + 8]
        end = pos + 8 + length
        if end + 4 > len(png_bytes):
            raise ValueError("Truncated PNG chunk")
        payload = png_bytes[pos + 8 : end]
        (expected_crc,) = struct.unpack(">I", png_bytes[end : end + 4])
        actual_crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(f"PNG CRC mismatch in chunk {ctype!r}")
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", payload)
            if width <= 0 or height <= 0 or bit_depth != 8 or color_type != 2:
                raise ValueError("Unsupported PNG IHDR format")
        elif ctype == b"IDAT":
            idat_parts.append(payload)
        elif ctype == b"IEND":
            saw_iend = True
            break
        pos = end + 4
    if not saw_iend or width <= 0 or height <= 0 or not idat_parts:
        raise ValueError("Incomplete PNG stream")
    raw = zlib.decompress(b"".join(idat_parts))
    if len(raw) != height * (1 + width * 3):
        raise ValueError("Corrupted PNG decompressed scanline length")
    return width, height


def _fsync_dir(directory: Path) -> None:
    fd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_bytes(final_path: Path, data: bytes, partial_suffix: str = ".partial") -> None:
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = final_path.with_name(final_path.name + partial_suffix)
    with open(tmp_path, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, final_path)
    _fsync_dir(final_path.parent)


@dataclass(frozen=True)
class CheckpointSpec:
    checkpoint_id: str
    x_m: float
    y_m: float
    z_m: float
    yaw_rad: float
    dwell_s: float = 1.0
    require_photo: bool = True
    xy_tolerance_m: float = 0.30
    yaw_tolerance_rad: float = math.radians(15.0)
    observation_yaws_rad: tuple[float, ...] = ()
    floor_id: str = ""
    submap_id: str = ""


@dataclass(frozen=True)
class PatrolRoute:
    route_id: str
    revision: int
    map_version: str
    floor_id: str
    scheduled_local_time: str
    timezone: str
    checkpoints: tuple[CheckpointSpec, ...]
    forbidden_zones: tuple[dict, ...] = ()
    raw_payload: dict = field(default_factory=dict)

    def accepts_floor(self, floor: str) -> bool:
        return floor == self.floor_id or (bool(floor) and any(cp.floor_id == floor for cp in self.checkpoints))


@dataclass(frozen=True)
class LocalizationSnapshot:
    session_id: int
    map_version: str
    floor_id: str
    state: int
    valid: bool
    stamp_s: float
    submap_id: str = ""


@dataclass(frozen=True)
class ExecutionEvent:
    request_id: int
    session_id: int
    map_version: str
    status: int
    detail: str = ""


@dataclass(frozen=True)
class CameraFrame:
    stamp_ns: int
    width: int
    height: int
    rgb_bytes: bytes


@dataclass(frozen=True)
class GoalCommand:
    request_id: int
    session_id: int
    map_version: str
    floor_id: str
    action_type: int
    visit_index: int
    checkpoint_id: str
    x_m: float
    y_m: float
    z_m: float
    yaw_rad: float
    reason_summary: str
    submap_id: str = ""


def load_patrol_route(
    source: str | Path | dict,
    expected_checkpoint_count: int | None = None,
) -> PatrolRoute:
    if isinstance(source, dict):
        data = dict(source)
    else:
        data = json.loads(Path(source).read_text(encoding="utf-8"))
    for req in ("route_id", "revision", "map_version", "floor_id", "checkpoints"):
        if req not in data:
            raise ValueError(f"Patrol route missing required field '{req}'")
    raw_cps = data["checkpoints"]
    if not isinstance(raw_cps, list) or not raw_cps:
        raise ValueError("Patrol route checkpoints must be a non-empty list")
    if expected_checkpoint_count is not None and len(raw_cps) != expected_checkpoint_count:
        raise ValueError(
            f"Expected {expected_checkpoint_count} checkpoints, got {len(raw_cps)}"
        )
    checkpoints: list[CheckpointSpec] = []
    for item in raw_cps:
        pos = item["position_map"]
        if len(pos) != 3:
            raise ValueError("checkpoint position_map must be [x, y, z]")
        name = str(item["checkpoint_id"])
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("Invalid checkpoint name")
        if not all(math.isfinite(float(v)) for v in (*pos, item.get("yaw_rad",0.), *item.get("observation_yaws_rad",()))):
            raise ValueError("Nonfinite checkpoint geometry")
        checkpoints.append(
            CheckpointSpec(
                checkpoint_id=str(item["checkpoint_id"]),
                floor_id=str(item.get("floor_id", data["floor_id"])),
                submap_id=str(item.get("submap_id", item.get("floor_id", ""))),
                x_m=float(pos[0]),
                y_m=float(pos[1]),
                z_m=float(pos[2]),
                yaw_rad=float(item.get("yaw_rad", 0.0)),
                dwell_s=max(0.0, float(item.get("dwell_s", 1.0))),
                require_photo=bool(item.get("require_photo", True)),
                xy_tolerance_m=float(item.get("xy_tolerance_m", 0.30)),
                yaw_tolerance_rad=float(item.get("yaw_tolerance_rad", math.radians(15.0))),
                observation_yaws_rad=tuple(
                    float(v) for v in item.get("observation_yaws_rad", ())
                ),
            )
        )
    return PatrolRoute(
        route_id=str(data["route_id"]),
        revision=int(data["revision"]),
        map_version=str(data["map_version"]),
        floor_id=str(data["floor_id"]),
        scheduled_local_time=str(data.get("scheduled_local_time", "")),
        timezone=str(data.get("timezone", "UTC")),
        checkpoints=tuple(checkpoints),
        forbidden_zones=tuple(data.get("forbidden_zones", ())),
        raw_payload=data,
    )


def scheduled_slot_for(route: PatrolRoute, now: dt.datetime) -> str | None:
    """Return the due local calendar slot, independent of process and ROS start time."""
    if not route.scheduled_local_time:
        return None
    zone = ZoneInfo(route.timezone)
    local = now.astimezone(zone)
    value = route.scheduled_local_time
    if "T" in value:
        due = dt.datetime.fromisoformat(value)
        due = due.astimezone(zone) if due.tzinfo else due.replace(tzinfo=zone)
    else:
        due = dt.datetime.combine(local.date(), dt.time.fromisoformat(value), zone)
    return due.isoformat() if local >= due else None


class StationaryWindow:
    """Require a continuous series of fresh velocity samples after a stop acknowledgement."""

    def __init__(self, after_ns: int = 0):
        self.after_ns = after_ns
        self.last_ns = 0
        self.last_time = -math.inf
        self.since = None

    def observe(self, stamp_ns, now_ns, mono, speed, yaw_rate):
        if (stamp_ns <= max(self.last_ns, self.after_ns) or
                not 0 <= now_ns - stamp_ns <= 250_000_000):
            self.since = None
            return
        if mono - self.last_time > .25 or stamp_ns - self.last_ns > 250_000_000:
            self.since = None
        self.last_ns, self.last_time = stamp_ns, mono
        if abs(speed) < .02 and abs(yaw_rate) <= .08:
            if self.since is None:
                self.since = mono
        else:
            self.since = None

    def settled(self, mono, now_ns):
        return (self.since is not None and self.last_time - self.since >= .25
                and 0 <= mono - self.last_time <= .25
                and 0 <= now_ns - self.last_ns <= 250_000_000)


class PatrolLedger:
    """Power-loss durable SQLite mission ledger with non-reused monotonic request_ids."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = FULL")
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS routes (
                    route_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    map_version TEXT NOT NULL,
                    floor_id TEXT NOT NULL,
                    scheduled_local_time TEXT NOT NULL,
                    timezone TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (route_id, revision)
                );
                CREATE TABLE IF NOT EXISTS checkpoints (
                    route_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    visit_index INTEGER NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    x_m REAL NOT NULL,
                    y_m REAL NOT NULL,
                    z_m REAL NOT NULL,
                    yaw_rad REAL NOT NULL,
                    dwell_s REAL NOT NULL,
                    require_photo INTEGER NOT NULL,
                    PRIMARY KEY (route_id, revision, visit_index)
                );
                CREATE TABLE IF NOT EXISTS mission_runs (
                    run_id TEXT PRIMARY KEY,
                    mission_id TEXT NOT NULL,
                    route_id TEXT NOT NULL,
                    route_revision INTEGER NOT NULL,
                    scheduled_trigger_key TEXT NOT NULL UNIQUE,
                    map_version TEXT NOT NULL,
                    floor_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    start_reason TEXT NOT NULL,
                    end_reason TEXT NOT NULL DEFAULT '',
                    started_at_s REAL NOT NULL,
                    ended_at_s REAL
                );
                CREATE TABLE IF NOT EXISTS nav_attempts (
                    request_id INTEGER PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    visit_index INTEGER NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    action_type INTEGER NOT NULL,
                    session_id INTEGER NOT NULL,
                    map_version TEXT NOT NULL,
                    sent_at_s REAL NOT NULL,
                    accepted_at_s REAL,
                    terminal_status TEXT,
                    failure_reason TEXT NOT NULL DEFAULT '',
                    ended_at_s REAL
                );
                CREATE TABLE IF NOT EXISTS checkpoint_evidence (
                    run_id TEXT NOT NULL,
                    visit_index INTEGER NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    request_id INTEGER NOT NULL,
                    map_version TEXT NOT NULL,
                    floor_id TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    capture_stamp_ns INTEGER,
                    pose_x_m REAL,
                    pose_y_m REAL,
                    pose_z_m REAL,
                    pose_yaw_rad REAL,
                    photo_path TEXT NOT NULL DEFAULT '',
                    photo_sha256 TEXT NOT NULL DEFAULT '',
                    verified INTEGER NOT NULL,
                    detail TEXT NOT NULL DEFAULT '',
                    committed_at_s REAL NOT NULL,
                    PRIMARY KEY (run_id, visit_index)
                );
                CREATE TABLE IF NOT EXISTS operator_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    visit_index INTEGER,
                    detail TEXT NOT NULL,
                    created_at_s REAL NOT NULL
                );
                """
            )
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key = 'next_request_id'"
            ).fetchone()
            max_req = self._conn.execute(
                "SELECT COALESCE(MAX(request_id), 0) AS m FROM nav_attempts"
            ).fetchone()["m"]
            next_id = max(int(row["value"]) if row else 1, int(max_req) + 1)
            self._conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('next_request_id', ?)",
                (str(next_id),),
            )

    def close(self) -> None:
        self._conn.close()

    def register_route(self, route: PatrolRoute) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO routes(
                    route_id, revision, map_version, floor_id,
                    scheduled_local_time, timezone, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    route.route_id,
                    route.revision,
                    route.map_version,
                    route.floor_id,
                    route.scheduled_local_time,
                    route.timezone,
                    json.dumps(route.raw_payload, ensure_ascii=False),
                ),
            )
            for idx, cp in enumerate(route.checkpoints):
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO checkpoints(
                        route_id, revision, visit_index, checkpoint_id,
                        x_m, y_m, z_m, yaw_rad, dwell_s, require_photo
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        route.route_id,
                        route.revision,
                        idx,
                        cp.checkpoint_id,
                        cp.x_m,
                        cp.y_m,
                        cp.z_m,
                        cp.yaw_rad,
                        cp.dwell_s,
                        int(cp.require_photo),
                    ),
                )

    def find_unfinished_run(
        self, route_id: str, route_revision: int, map_version: str
    ) -> str | None:
        row = self._conn.execute(
            """SELECT run_id FROM mission_runs
               WHERE route_id = ? AND route_revision = ? AND map_version = ? AND status = 'RUNNING'
               ORDER BY started_at_s DESC LIMIT 1""",
            (route_id, route_revision, map_version),
        ).fetchone()
        return row["run_id"] if row else None

    def ensure_mission_run(
        self,
        route: PatrolRoute,
        scheduled_slot: str,
        start_reason: str = "scheduled",
        now_s: float | None = None,
    ) -> str:
        trigger_key = f"{route.route_id}@rev{route.revision}@{scheduled_slot}"
        existing = self._conn.execute(
            "SELECT run_id, map_version, floor_id FROM mission_runs WHERE scheduled_trigger_key = ?",
            (trigger_key,),
        ).fetchone()
        if existing:
            if existing["map_version"] != route.map_version or existing["floor_id"] != route.floor_id:
                raise ValueError("Scheduled run is bound to a different map or floor")
            return str(existing["run_id"])
        self.register_route(route)
        run_id = f"run_{route.route_id}_r{route.revision}_{uuid.uuid4().hex[:8]}"
        ts = time.time() if now_s is None else now_s
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO mission_runs(
                    run_id, mission_id, route_id, route_revision,
                    scheduled_trigger_key, map_version, floor_id,
                    status, start_reason, started_at_s
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'RUNNING', ?, ?)
                """,
                (
                    run_id,
                    f"{route.route_id}:{scheduled_slot}",
                    route.route_id,
                    route.revision,
                    trigger_key,
                    route.map_version,
                    route.floor_id,
                    start_reason,
                    ts,
                ),
            )
        return run_id

    def allocate_request_id(self) -> int:
        with self._conn:
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key = 'next_request_id'"
            ).fetchone()
            req_id = int(row["value"]) if row else 1
            self._conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('next_request_id', ?)",
                (str(req_id + 1),),
            )
            return req_id

    def record_nav_attempt(
        self,
        *,
        request_id: int,
        run_id: str,
        visit_index: int,
        checkpoint_id: str,
        attempt: int,
        action_type: int,
        session_id: int,
        map_version: str,
        sent_at_s: float,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO nav_attempts(
                    request_id, run_id, visit_index, checkpoint_id, attempt,
                    action_type, session_id, map_version, sent_at_s
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    run_id,
                    visit_index,
                    checkpoint_id,
                    attempt,
                    action_type,
                    session_id,
                    map_version,
                    sent_at_s,
                ),
            )

    def mark_attempt_accepted(self, request_id: int, accepted_at_s: float) -> None:
        with self._conn:
            self._conn.execute(
                """
                UPDATE nav_attempts
                SET accepted_at_s = COALESCE(accepted_at_s, ?)
                WHERE request_id = ?
                """,
                (accepted_at_s, request_id),
            )

    def finish_nav_attempt(
        self,
        request_id: int,
        terminal_status: str,
        failure_reason: str,
        ended_at_s: float,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                UPDATE nav_attempts
                SET terminal_status = ?, failure_reason = ?, ended_at_s = ?
                WHERE request_id = ?
                """,
                (terminal_status, failure_reason, ended_at_s, request_id),
            )

    def open_attempts(self, run_id: str) -> list[sqlite3.Row]:
        return list(
            self._conn.execute(
                "SELECT * FROM nav_attempts WHERE run_id = ? AND terminal_status IS NULL",
                (run_id,),
            ).fetchall()
        )

    def get_attempt(self, request_id: int) -> sqlite3.Row | None:
        return self._conn.execute(
            "SELECT * FROM nav_attempts WHERE request_id = ?",
            (request_id,),
        ).fetchone()

    def attempt_count_for_visit(self, run_id: str, visit_index: int) -> int:
        row = self._conn.execute(
            """
            SELECT COUNT(*) AS c FROM nav_attempts
            WHERE run_id = ? AND visit_index = ? AND action_type = ?
            """,
            (run_id, visit_index, ACTION_GOTO_PLACE),
        ).fetchone()
        return int(row["c"])

    def commit_checkpoint_evidence(
        self,
        *,
        run_id: str,
        visit_index: int,
        checkpoint_id: str,
        request_id: int,
        map_version: str,
        floor_id: str,
        outcome: str,
        capture_stamp_ns: int | None,
        pose: tuple[float, float, float, float] | None,
        photo_path: str,
        photo_sha256: str,
        verified: bool,
        detail: str,
        committed_at_s: float,
    ) -> None:
        px, py, pz, pyaw = pose if pose is not None else (None, None, None, None)
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO checkpoint_evidence(
                    run_id, visit_index, checkpoint_id, request_id,
                    map_version, floor_id, outcome, capture_stamp_ns,
                    pose_x_m, pose_y_m, pose_z_m, pose_yaw_rad,
                    photo_path, photo_sha256, verified, detail, committed_at_s
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    visit_index,
                    checkpoint_id,
                    request_id,
                    map_version,
                    floor_id,
                    outcome,
                    capture_stamp_ns,
                    px,
                    py,
                    pz,
                    pyaw,
                    photo_path,
                    photo_sha256,
                    int(verified),
                    detail,
                    committed_at_s,
                ),
            )

    def list_evidence(self, run_id: str) -> dict[int, sqlite3.Row]:
        rows = self._conn.execute(
            "SELECT * FROM checkpoint_evidence WHERE run_id = ? ORDER BY visit_index ASC",
            (run_id,),
        ).fetchall()
        return {int(r["visit_index"]): r for r in rows}

    def record_operator_event(
        self,
        run_id: str,
        event_type: str,
        detail: str,
        created_at_s: float,
        visit_index: int | None = None,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO operator_events(run_id, event_type, visit_index, detail, created_at_s)
                VALUES (?, ?, ?, ?, ?)
                """,
                (run_id, event_type, visit_index, detail, created_at_s),
            )

    def list_operator_events(self, run_id: str) -> list[sqlite3.Row]:
        return list(
            self._conn.execute(
                "SELECT * FROM operator_events WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()
        )

    def finish_mission_run(
        self, run_id: str, status: str, end_reason: str, ended_at_s: float
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                UPDATE mission_runs
                SET status = ?, end_reason = ?, ended_at_s = ?
                WHERE run_id = ?
                """,
                (status, end_reason, ended_at_s, run_id),
            )

    def stop_for_map_change(self, run_id: str, mono_s: float) -> None:
        with self._conn:
            self._conn.execute(
                """UPDATE nav_attempts SET terminal_status = 'PREEMPTED_OPERATOR',
                   failure_reason = 'Map change', ended_at_s = ?
                   WHERE run_id = ? AND terminal_status IS NULL""",
                (mono_s, run_id),
            )
            self._conn.execute(
                """UPDATE mission_runs SET status = 'STOPPED', end_reason = 'Map change',
                   ended_at_s = ? WHERE run_id = ? AND status = 'RUNNING'""",
                (mono_s, run_id),
            )


class PatrolEngine:
    """Pure state machine for multi-floor offline patrol, disambiguation, replanning, and recovery."""

    def __init__(
        self,
        *,
        route: PatrolRoute,
        ledger: PatrolLedger,
        evidence_dir: str | Path,
        run_id: str,
        dispatch_fn: Callable[[GoalCommand], None],
        pose_lookup_fn: Callable[[int], tuple[float, float, float, float] | None],
        settled_fn: Callable[[], bool],
        frame_fn: Callable[[], CameraFrame | None],
        max_blockage_replans: int = 3,
        max_disambig_attempts: int = 2,
        multi_floor: bool = False,
        max_loc_age_s: float = 0.5,
        capture_timeout_s: float = 5.0,
    ) -> None:
        self.route = route
        self.ledger = ledger
        self.run_id = run_id
        self.run_evidence_dir = Path(evidence_dir) / run_id
        self.run_evidence_dir.mkdir(parents=True, exist_ok=True)
        self._dispatch_fn = dispatch_fn
        self._pose_lookup_fn = pose_lookup_fn
        self._settled_fn = settled_fn
        self._frame_fn = frame_fn
        self._max_blockage_replans = max_blockage_replans
        self._max_disambig_attempts = max(0, max_disambig_attempts)
        self._multi_floor = multi_floor or any(
            cp.floor_id and cp.floor_id != route.floor_id for cp in route.checkpoints)
        self._locked_floor = ""
        self._fault_retries = 0
        self._view = 0
        self._view_files = []
        self._max_loc_age_s = max_loc_age_s
        self._capture_timeout_s = capture_timeout_s

        self._loc: LocalizationSnapshot | None = None
        self._loc_mono_s: float = -1e9
        self._paused = False
        self._taken_over = False
        self._reconciled = False

        self._active_cmd: GoalCommand | None = None
        self._arrival_mono_s: float | None = None
        self._arrival_ros_ns: int | None = None
        self._blockage_replans_for_visit = 0
        self._disambig_attempts = 0
        self._visit_started_mono_s: dict[int, float] = {}
        self._visit_latency_s: dict[int, float] = {}
        self.current_visit_index = self._first_unfinished_visit()

    def _observation(self, cp):
        # The heading sequence is absolute in map. Use the normal controller
        # and a distinct request ID for every turn, even at unchanged XY.
        if not cp.observation_yaws_rad:
            return cp
        return replace(cp, yaw_rad=cp.observation_yaws_rad[self._view], require_photo=True)

    def _complete_views(self, cp, meta):
        if not cp.observation_yaws_rad:
            return True
        views = meta.get("observations", [])
        if len(views) != len(cp.observation_yaws_rad):
            return False
        for yaw, view in zip(cp.observation_yaws_rad, views):
            if Path(view["file"]).name != view["file"]:
                return False
            raw = (self.run_evidence_dir / view["file"]).read_bytes()
            verify_png_bytes(raw)
            if (hashlib.sha256(raw).hexdigest() != view["sha256"] or
                    not self._pose_within_checkpoint(replace(cp, yaw_rad=yaw), view["pose"])):
                return False
        return True

    def _first_unfinished_visit(self) -> int:
        done = self.ledger.list_evidence(self.run_id)
        for idx in range(len(self.route.checkpoints)):
            if idx not in done:
                return idx
        return len(self.route.checkpoints)

    @property
    def is_finished(self) -> bool:
        return self._reconciled and self.current_visit_index >= len(self.route.checkpoints)

    def reconcile_after_restart(self, mono_s: float) -> bool:
        """Reconcile partial/finalized disk evidence and open attempts after power loss."""
        open_rows = self.ledger.open_attempts(self.run_id)
        if open_rows and not self._settled_fn():
            return False

        for row in open_rows:
            self.ledger.finish_nav_attempt(
                int(row["request_id"]),
                "INTERRUPTED_POWER_LOSS",
                "Recovered after power loss/process restart once chassis settled",
                mono_s,
            )

        # 1) Clean any `.partial` files left behind by interrupted writes.
        for path in sorted(self.run_evidence_dir.glob("*.partial")):
            try:
                path.unlink()
            except OSError:
                pass

        # 2) Verify already-committed DB evidence still has intact verified photos on disk.
        committed = self.ledger.list_evidence(self.run_id)
        for v_idx, row in committed.items():
            if row["outcome"] != "ARRIVED_CAPTURED" or not (self.route.checkpoints[v_idx].require_photo or self.route.checkpoints[v_idx].observation_yaws_rad):
                continue
            photo_path = Path(str(row["photo_path"]))
            intact = False
            if photo_path.is_file():
                try:
                    raw = photo_path.read_bytes()
                    verify_png_bytes(raw)
                    intact = hashlib.sha256(raw).hexdigest() == str(row["photo_sha256"])
                    cp = self.route.checkpoints[v_idx]
                    if intact and cp.observation_yaws_rad:
                        intact = self._complete_views(cp, json.loads(photo_path.with_suffix(".meta.json").read_text()))
                except Exception:
                    intact = False
            if not intact:
                self.ledger.commit_checkpoint_evidence(
                    run_id=self.run_id,
                    visit_index=v_idx,
                    checkpoint_id=str(row["checkpoint_id"]),
                    request_id=int(row["request_id"]),
                    map_version=str(row["map_version"]),
                    floor_id=str(row["floor_id"]),
                    outcome="ANOMALY_REVIEW",
                    capture_stamp_ns=row["capture_stamp_ns"],
                    pose=(
                        row["pose_x_m"],
                        row["pose_y_m"],
                        row["pose_z_m"],
                        row["pose_yaw_rad"],
                    ),
                    photo_path=str(photo_path),
                    photo_sha256=str(row["photo_sha256"]),
                    verified=False,
                    detail="Committed photo missing or digest corrupted on disk after restart",
                    committed_at_s=mono_s,
                )
                self.ledger.record_operator_event(
                    self.run_id,
                    "ANOMALY_MISSING_PHOTO",
                    f"visit={v_idx} photo missing or corrupted: {photo_path}",
                    mono_s,
                    visit_index=v_idx,
                )

        # 3) Backfill finalized photo + meta sidecar whose DB transaction didn't commit before power loss.
        committed = self.ledger.list_evidence(self.run_id)
        for meta_path in sorted(self.run_evidence_dir.glob("*.meta.json")):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                v_idx = int(meta["visit_index"])
                if v_idx in committed or meta.get("run_id") != self.run_id:
                    continue
                if not (0 <= v_idx < len(self.route.checkpoints)):
                    continue
                cp = self.route.checkpoints[v_idx]
                req_id = int(meta["request_id"])
                attempt_row = self.ledger.get_attempt(req_id)
                if attempt_row is None:
                    continue
                if (
                    str(attempt_row["run_id"]) != self.run_id
                    or int(attempt_row["visit_index"]) != v_idx
                    or attempt_row["session_id"] != meta["session_id"]
                    or attempt_row["checkpoint_id"] != cp.checkpoint_id
                    or attempt_row["action_type"] != ACTION_GOTO_PLACE
                    or attempt_row["map_version"] != self.route.map_version
                    or int(meta["capture_stamp_ns"]) <= 0
                    or meta_path.name != f"v{v_idx:02d}_{cp.checkpoint_id}_req{req_id}.meta.json"
                    or str(meta.get("checkpoint_id")) != cp.checkpoint_id
                    or str(meta.get("map_version")) != self.route.map_version
                    or str(meta.get("floor_id")) != (cp.floor_id or self.route.floor_id)
                ):
                    continue
                png_path = meta_path.with_name(meta_path.name[: -len(".meta.json")] + ".png")
                if not png_path.is_file():
                    continue
                png_bytes = png_path.read_bytes()
                verify_png_bytes(png_bytes)
                digest = hashlib.sha256(png_bytes).hexdigest()
                if digest != str(meta.get("photo_sha256")):
                    continue
                px = float(meta["pose_x_m"])
                py = float(meta["pose_y_m"])
                pz = float(meta["pose_z_m"])
                pyaw = float(meta["pose_yaw_rad"])
                if not self._complete_views(cp, meta):
                    continue
                if cp.observation_yaws_rad:
                    cp = replace(cp, yaw_rad=cp.observation_yaws_rad[-1])
                if not self._pose_within_checkpoint(cp, (px, py, pz, pyaw)):
                    continue
                self.ledger.finish_nav_attempt(
                    req_id, "GOAL_REACHED_RECONCILED", "", mono_s
                )
                self.ledger.commit_checkpoint_evidence(
                    run_id=self.run_id,
                    visit_index=v_idx,
                    checkpoint_id=cp.checkpoint_id,
                    request_id=req_id,
                    map_version=self.route.map_version,
                    floor_id=cp.floor_id or self.route.floor_id,
                    outcome="ARRIVED_CAPTURED",
                    capture_stamp_ns=int(meta["capture_stamp_ns"]),
                    pose=(px, py, pz, pyaw),
                    photo_path=str(png_path),
                    photo_sha256=digest,
                    verified=True,
                    detail="Reconciled verified finalized photo after restart",
                    committed_at_s=mono_s,
                )
                committed[v_idx] = self.ledger.list_evidence(self.run_id)[v_idx]
            except (KeyError, TypeError, ValueError, OverflowError, OSError, zlib.error, struct.error):
                continue

        self._active_cmd = None
        self._arrival_mono_s = None
        self._arrival_ros_ns = None
        self._blockage_replans_for_visit = 0
        self.current_visit_index = self._first_unfinished_visit()
        self._reconciled = True
        if self.is_finished:
            self.ledger.finish_mission_run(
                self.run_id, "COMPLETED", "All checkpoints processed", mono_s
            )
        return True

    def pause(self, reason: str, mono_s: float) -> None:
        self._paused = True
        self.ledger.record_operator_event(
            self.run_id, "PAUSE", reason, mono_s, self.current_visit_index
        )
        self._issue_stop_if_active(reason, mono_s)

    def resume(self, reason: str, mono_s: float) -> None:
        self._paused = False
        self.ledger.record_operator_event(
            self.run_id, "RESUME", reason, mono_s, self.current_visit_index
        )

    def takeover(self, reason: str, mono_s: float) -> None:
        self._taken_over = True
        self.ledger.record_operator_event(
            self.run_id, "TAKEOVER", reason, mono_s, self.current_visit_index
        )
        self._issue_stop_if_active(reason, mono_s)

    def release_takeover(self, reason: str, mono_s: float) -> None:
        self._taken_over = False
        self.ledger.record_operator_event(
            self.run_id, "RELEASE_TAKEOVER", reason, mono_s, self.current_visit_index
        )

    def retry(self, reason: str, mono_s: float) -> None:
        if self.is_finished or self._taken_over:
            raise ValueError("No current autonomous visit to retry")
        self._issue_stop_if_active(reason, mono_s)
        self._fault_retries = self._blockage_replans_for_visit = 0
        self._view = 0
        self._view_files.clear()
        self.ledger.record_operator_event(self.run_id, "RETRY", reason, mono_s, self.current_visit_index)

    def approve_skip(self, visit_index: int, reason: str, mono_s: float) -> None:
        if visit_index != self.current_visit_index or self.is_finished:
            raise ValueError("Can only skip the current active visit_index")
        cp = self.route.checkpoints[visit_index]
        self._issue_stop_if_active(f"Approved skip: {reason}", mono_s)
        req_id = self.ledger.allocate_request_id()
        self.ledger.record_operator_event(
            self.run_id, "APPROVE_SKIP", reason, mono_s, visit_index=visit_index
        )
        self.ledger.commit_checkpoint_evidence(
            run_id=self.run_id,
            visit_index=visit_index,
            checkpoint_id=cp.checkpoint_id,
            request_id=req_id,
            map_version=self.route.map_version,
            floor_id=cp.floor_id or self.route.floor_id,
            outcome="SKIPPED_APPROVED",
            capture_stamp_ns=None,
            pose=None,
            photo_path="",
            photo_sha256="",
            verified=False,
            detail=reason,
            committed_at_s=mono_s,
        )
        self._advance_visit(mono_s)

    def _issue_stop_if_active(self, reason: str, mono_s: float) -> None:
        if self._active_cmd is None:
            return
        self.ledger.finish_nav_attempt(
            self._active_cmd.request_id, "PREEMPTED_OPERATOR", reason, mono_s
        )
        if self._loc is not None:
            stop_req = self.ledger.allocate_request_id()
            self._dispatch_fn(
                GoalCommand(
                    request_id=stop_req,
                    session_id=self._loc.session_id,
                    map_version=self.route.map_version,
                    floor_id=self._loc.floor_id,
                    action_type=ACTION_STOP,
                    visit_index=self.current_visit_index,
                    checkpoint_id=self._active_cmd.checkpoint_id,
                    x_m=0.0,
                    y_m=0.0,
                    z_m=0.0,
                    yaw_rad=0.0,
                    reason_summary=reason,
                )
            )
        self._active_cmd = None
        self._arrival_mono_s = None
        self._arrival_ros_ns = None

    def on_localization(self, loc: LocalizationSnapshot, mono_s: float) -> None:
        if self._loc is not None and loc.session_id < self._loc.session_id:
            return
        if self._loc is not None and loc.session_id != self._loc.session_id:
            # Session reset invalidates any in-flight command without reusing old request_id.
            if self._active_cmd is not None:
                self.ledger.finish_nav_attempt(
                    self._active_cmd.request_id,
                    "SESSION_RESET",
                    "Localization session_id changed",
                    mono_s,
                )
            self._active_cmd = None
            self._arrival_mono_s = None
            self._arrival_ros_ns = None
            self._disambig_attempts = 0
            self._locked_floor = ""
            self._view = 0
            self._view_files.clear()
        if loc.valid and loc.state == STATE_TRACKING and loc.map_version == self.route.map_version:
            self._locked_floor = loc.floor_id
            self._disambig_attempts = 0
        self._loc = loc
        self._loc_mono_s = mono_s

    def on_execution_status(
        self, event: ExecutionEvent, mono_s: float, ros_now_ns: int
    ) -> None:
        if self._active_cmd is None:
            return
        if (
            event.request_id != self._active_cmd.request_id
            or event.session_id != self._active_cmd.session_id
            or event.map_version != self._active_cmd.map_version
        ):
            return

        if event.status in (STATUS_ACCEPTED, STATUS_EXECUTING):
            self.ledger.mark_attempt_accepted(event.request_id, mono_s)
            return

        if event.status in (STATUS_WAITING_SERVER, STATUS_CANCELING):
            return

        if self._active_cmd.action_type == ACTION_DISAMBIGUATE_ODOM:
            self.ledger.finish_nav_attempt(
                event.request_id, f"DISAMBIG_STATUS_{event.status}", event.detail, mono_s
            )
            self._active_cmd = None
            return

        if event.status == STATUS_GOAL_REACHED:
            self._arrival_mono_s = mono_s
            self._arrival_ros_ns = ros_now_ns
            return

        if event.status in (STATUS_TOPO_BLOCKED, STATUS_TERRAIN_HAZARD):
            self.ledger.finish_nav_attempt(
                event.request_id, "TOPO_BLOCKED", event.detail, mono_s
            )
            failed_req = self._active_cmd.request_id
            self._active_cmd = None
            self._arrival_mono_s = None
            self._arrival_ros_ns = None
            if self._blockage_replans_for_visit < self._max_blockage_replans:
                self._blockage_replans_for_visit += 1
                return
            cp = self.route.checkpoints[self.current_visit_index]
            self.ledger.commit_checkpoint_evidence(
                run_id=self.run_id,
                visit_index=self.current_visit_index,
                checkpoint_id=cp.checkpoint_id,
                request_id=failed_req,
                map_version=self.route.map_version,
                floor_id=cp.floor_id or self.route.floor_id,
                outcome="FAILED_BLOCKED",
                capture_stamp_ns=None,
                pose=None,
                photo_path="",
                photo_sha256="",
                verified=False,
                detail=f"Exceeded max blockage replans ({self._max_blockage_replans}): {event.detail}",
                committed_at_s=mono_s,
            )
            self._advance_visit(mono_s)
            return

        if event.status in (
            STATUS_LOCALIZATION_LOST,
            STATUS_REJECTED,
            STATUS_CANCELED,
        ):
            self.ledger.finish_nav_attempt(
                event.request_id, f"TRANSIENT_{event.status}", event.detail, mono_s
            )
            self._active_cmd = None
            self._arrival_mono_s = None
            self._arrival_ros_ns = None
            return

        if event.status in (STATUS_SYSTEM_FAULT, STATUS_TIMEOUT):
            self.ledger.finish_nav_attempt(
                event.request_id, f"FAULT_{event.status}", event.detail, mono_s
            )
            self._active_cmd = None
            self._arrival_mono_s = self._arrival_ros_ns = None
            if self._fault_retries < 1:
                self._fault_retries += 1
                return
            cp = self.route.checkpoints[self.current_visit_index]
            self.ledger.commit_checkpoint_evidence(
                run_id=self.run_id,
                visit_index=self.current_visit_index,
                checkpoint_id=cp.checkpoint_id,
                request_id=event.request_id,
                map_version=self.route.map_version,
                floor_id=cp.floor_id or self.route.floor_id,
                outcome="FAILED_EXECUTION",
                capture_stamp_ns=None,
                pose=None,
                photo_path="",
                photo_sha256="",
                verified=False,
                detail=event.detail,
                committed_at_s=mono_s,
            )
            self._active_cmd = None
            self._advance_visit(mono_s)

    def _loc_fresh(self, mono_s: float, ros_now_ns: int) -> bool:
        if (
            self._loc is None
            or (mono_s - self._loc_mono_s) > self._max_loc_age_s
            or self._loc.session_id == 0
            or self._loc.map_version != self.route.map_version
            or not self.route.accepts_floor(self._loc.floor_id)
        ):
            return False
        if ros_now_ns > 0 and self._loc.stamp_s > 0.0:
            if (ros_now_ns * 1e-9 - self._loc.stamp_s) > self._max_loc_age_s:
                return False
        return True

    @staticmethod
    def _pose_within_checkpoint(
        cp: CheckpointSpec, pose: tuple[float, float, float, float]
    ) -> bool:
        px, py, pz, pyaw = pose
        xy_err = math.hypot(px - cp.x_m, py - cp.y_m)
        yaw_err = abs(_wrap_angle(pyaw - cp.yaw_rad))
        return abs(pz - cp.z_m) <= .35 and xy_err <= cp.xy_tolerance_m and yaw_err <= cp.yaw_tolerance_rad

    def _advance_visit(self, mono_s: float) -> None:
        self._fault_retries = self._view = 0
        self._view_files.clear()
        if self.current_visit_index in self._visit_started_mono_s:
            self._visit_latency_s[self.current_visit_index] = (
                mono_s - self._visit_started_mono_s[self.current_visit_index]
            )
        self._active_cmd = None
        self._arrival_mono_s = None
        self._arrival_ros_ns = None
        self._blockage_replans_for_visit = 0
        self.current_visit_index = self._first_unfinished_visit()
        if self.is_finished:
            self.ledger.finish_mission_run(
                self.run_id, "COMPLETED", "All checkpoints processed", mono_s
            )

    def step(self, mono_s: float, ros_now_ns: int) -> None:
        if self._paused or self._taken_over:
            return
        if not self._reconciled and not self.reconcile_after_restart(mono_s):
            return
        if self.is_finished:
            return
        if not self._loc_fresh(mono_s, ros_now_ns):
            return
        assert self._loc is not None

        # Handle post-arrival dwell + fresh evidence photo capture
        if self._active_cmd is not None and self._arrival_mono_s is not None:
            cp = self.route.checkpoints[self.current_visit_index]
            if (not self._loc.valid or self._loc.floor_id != (cp.floor_id or self.route.floor_id)
                    or (cp.submap_id and self._loc.submap_id and self._loc.submap_id != cp.submap_id)):
                self.ledger.finish_nav_attempt(
                    self._active_cmd.request_id,
                    "ARRIVAL_LOC_LOST",
                    "Localization lost during checkpoint dwell",
                    mono_s,
                )
                self._active_cmd = None
                self._arrival_mono_s = None
                self._arrival_ros_ns = None
                return
            if (mono_s - self._arrival_mono_s) < cp.dwell_s or not self._settled_fn():
                return
            self._capture_and_commit(self._observation(cp), mono_s, ros_now_ns)
            return

        if self._active_cmd is not None:
            return

        # Cold-start corridor ambiguity -> bounded pure-odom motion excitation
        if (
            not self._loc.valid
            and self._loc.state == STATE_AMBIGUOUS
            and (not self._multi_floor or self._locked_floor == self._loc.floor_id)
            and self._disambig_attempts < self._max_disambig_attempts
            and self._settled_fn()
        ):
            cp = self.route.checkpoints[self.current_visit_index]
            req_id = self.ledger.allocate_request_id()
            self._disambig_attempts += 1
            dx_m = 0.45 if (self._disambig_attempts % 2 == 1) else 0.0
            dyaw = 0.0 if (self._disambig_attempts % 2 == 1) else math.radians(20.0)
            self.ledger.record_nav_attempt(
                request_id=req_id,
                run_id=self.run_id,
                visit_index=self.current_visit_index,
                checkpoint_id=cp.checkpoint_id,
                attempt=self._disambig_attempts,
                action_type=ACTION_DISAMBIGUATE_ODOM,
                session_id=self._loc.session_id,
                map_version=self.route.map_version,
                sent_at_s=mono_s,
            )
            cmd = GoalCommand(
                request_id=req_id,
                session_id=self._loc.session_id,
                map_version=self.route.map_version,
                floor_id=self._loc.floor_id,
                action_type=ACTION_DISAMBIGUATE_ODOM,
                visit_index=self.current_visit_index,
                checkpoint_id=cp.checkpoint_id,
                x_m=dx_m,
                y_m=0.0,
                z_m=0.0,
                yaw_rad=dyaw,
                reason_summary=f"odom_disambig_{self._disambig_attempts}",
            )
            self._active_cmd = cmd
            self._dispatch_fn(cmd)
            return

        if not self._loc.valid:
            return

        # Dispatch ACTION_GOTO_PLACE for current checkpoint (ledger recorded BEFORE publish!)
        cp = self.route.checkpoints[self.current_visit_index]
        cp = self._observation(cp)
        self._visit_started_mono_s.setdefault(self.current_visit_index, mono_s)
        req_id = self.ledger.allocate_request_id()
        attempt_no = (
            self.ledger.attempt_count_for_visit(self.run_id, self.current_visit_index) + 1
        )
        self.ledger.record_nav_attempt(
            request_id=req_id,
            run_id=self.run_id,
            visit_index=self.current_visit_index,
            checkpoint_id=cp.checkpoint_id,
            attempt=attempt_no,
            action_type=ACTION_GOTO_PLACE,
            session_id=self._loc.session_id,
            map_version=self.route.map_version,
            sent_at_s=mono_s,
        )
        cmd = GoalCommand(
            request_id=req_id,
            session_id=self._loc.session_id,
            map_version=self.route.map_version,
            floor_id=self._loc.floor_id,
            action_type=ACTION_GOTO_PLACE,
            visit_index=self.current_visit_index,
            checkpoint_id=cp.checkpoint_id,
            x_m=cp.x_m,
            y_m=cp.y_m,
            z_m=cp.z_m,
            yaw_rad=cp.yaw_rad,
            # Bind the request to the current floor and the destination to a submap.
            # Only a supported route from PCT can grant stair traversal.
            submap_id=cp.submap_id or cp.floor_id or self.route.floor_id,
            reason_summary=f"patrol_visit_{self.current_visit_index}_{cp.checkpoint_id}",
        )
        self._active_cmd = cmd
        self._dispatch_fn(cmd)

    def _capture_and_commit(
        self, cp: CheckpointSpec, mono_s: float, ros_now_ns: int
    ) -> None:
        assert self._active_cmd is not None
        assert self._arrival_mono_s is not None
        assert self._arrival_ros_ns is not None
        req_id = self._active_cmd.request_id

        if not cp.require_photo:
            pose = self._pose_lookup_fn(ros_now_ns)
            if pose is None or not self._pose_within_checkpoint(cp, pose):
                self._fail_capture(cp, req_id, "FAILED_POSE_DRIFT", "Pose drifted during dwell", mono_s)
                return
            self.ledger.finish_nav_attempt(req_id, "GOAL_REACHED", "", mono_s)
            self.ledger.commit_checkpoint_evidence(
                run_id=self.run_id,
                visit_index=self.current_visit_index,
                checkpoint_id=cp.checkpoint_id,
                request_id=req_id,
                map_version=self.route.map_version,
                floor_id=cp.floor_id or self.route.floor_id,
                outcome="ARRIVED_CAPTURED",
                capture_stamp_ns=ros_now_ns,
                pose=pose,
                photo_path="",
                photo_sha256="",
                verified=True,
                detail="Arrived without photo requirement",
                committed_at_s=mono_s,
            )
            self._advance_visit(mono_s)
            return

        frame = self._frame_fn()
        if frame is None or frame.stamp_ns < self._arrival_ros_ns:
            if (mono_s - self._arrival_mono_s) <= (cp.dwell_s + self._capture_timeout_s):
                return  # Wait for a fresh post-arrival camera frame
            self._fail_capture(
                cp,
                req_id,
                "FAILED_PHOTO_MISSING",
                "Timed out waiting for fresh post-arrival camera frame",
                mono_s,
            )
            return

        pose = self._pose_lookup_fn(frame.stamp_ns)
        if pose is None or not self._pose_within_checkpoint(cp, pose):
            self._fail_capture(
                cp,
                req_id,
                "FAILED_POSE_DRIFT",
                "Pose unavailable or outside checkpoint tolerance at photo capture timestamp",
                mono_s,
            )
            return

        stem = f"v{self.current_visit_index:02d}_{cp.checkpoint_id}_req{req_id}"
        final_png = self.run_evidence_dir / f"{stem}.png"
        final_meta = self.run_evidence_dir / f"{stem}.meta.json"
        partial_png = self.run_evidence_dir / f"{stem}.png.partial"
        try:
            png_bytes = encode_rgb_png(frame.width, frame.height, frame.rgb_bytes)
            with open(partial_png, "wb") as fh:
                fh.write(png_bytes)
                fh.flush()
                os.fsync(fh.fileno())
            disk_bytes = partial_png.read_bytes()
            verify_png_bytes(disk_bytes)
            digest = hashlib.sha256(disk_bytes).hexdigest()
            views = self._view_files + [dict(file=final_png.name, sha256=digest, pose=pose,
                yaw_rad=cp.yaw_rad, request_id=req_id, capture_stamp_ns=frame.stamp_ns)]
            meta_payload = json.dumps(
                {
                    "run_id": self.run_id,
                    "visit_index": self.current_visit_index,
                    "checkpoint_id": cp.checkpoint_id,
                    "request_id": req_id,
                    "session_id": self._active_cmd.session_id,
                    "map_version": self.route.map_version,
                    "floor_id": cp.floor_id or self.route.floor_id,
                    "submap_id": cp.submap_id,
                    "capture_stamp_ns": frame.stamp_ns,
                    "pose_x_m": pose[0],
                    "pose_y_m": pose[1],
                    "pose_z_m": pose[2],
                    "pose_yaw_rad": pose[3],
                    "photo_sha256": digest,
                    "observations": views,
                },
                indent=2,
            ).encode("utf-8")
            _atomic_write_bytes(final_meta, meta_payload)
            os.replace(partial_png, final_png)
            _fsync_dir(self.run_evidence_dir)
        except OSError as exc:
            self._fail_capture(cp, req_id, "FAILED_DISK_IO", str(exc), mono_s)
            return
        except Exception as exc:
            self._fail_capture(cp, req_id, "FAILED_IMAGE_VERIFY", str(exc), mono_s)
            return

        self.ledger.finish_nav_attempt(req_id, "GOAL_REACHED", "", mono_s)
        if self._view + 1 < len(cp.observation_yaws_rad):
            # Intermediate sidecars must never complete a visit during restart.
            self._view += 1
            self._view_files = views
            self._active_cmd = None
            self._arrival_mono_s = self._arrival_ros_ns = None
            return
        self.ledger.commit_checkpoint_evidence(
            run_id=self.run_id,
            visit_index=self.current_visit_index,
            checkpoint_id=cp.checkpoint_id,
            request_id=req_id,
            map_version=self.route.map_version,
            floor_id=cp.floor_id or self.route.floor_id,
            outcome="ARRIVED_CAPTURED",
            capture_stamp_ns=frame.stamp_ns,
            pose=pose,
            photo_path=str(final_png),
            photo_sha256=digest,
            verified=True,
            detail="Verified post-arrival photo and pose",
            committed_at_s=mono_s,
        )
        self._advance_visit(mono_s)

    def _fail_capture(
        self,
        cp: CheckpointSpec,
        request_id: int,
        outcome: str,
        detail: str,
        mono_s: float,
    ) -> None:
        self.ledger.finish_nav_attempt(request_id, outcome, detail, mono_s)
        self.ledger.commit_checkpoint_evidence(
            run_id=self.run_id,
            visit_index=self.current_visit_index,
            checkpoint_id=cp.checkpoint_id,
            request_id=request_id,
            map_version=self.route.map_version,
            floor_id=cp.floor_id or self.route.floor_id,
            outcome=outcome,
            capture_stamp_ns=None,
            pose=None,
            photo_path="",
            photo_sha256="",
            verified=False,
            detail=detail,
            committed_at_s=mono_s,
        )
        self._advance_visit(mono_s)

    def generate_report(self) -> dict:
        planned = len(self.route.checkpoints)
        evidence = self.ledger.list_evidence(self.run_id)
        events = self.ledger.list_operator_events(self.run_id)
        takeover_count = sum(1 for ev in events if ev["event_type"] == "TAKEOVER")

        arrived_count = 0
        qualified_photo_count = 0
        failed_count = 0
        skipped_count = 0
        anomaly_count = 0
        missing_photo_count = 0
        items: list[dict] = []

        for idx, cp in enumerate(self.route.checkpoints):
            row = evidence.get(idx)
            if row is None:
                failed_count += 1
                if cp.require_photo:
                    missing_photo_count += 1
                items.append(
                    {
                        "visit_index": idx,
                        "checkpoint_id": cp.checkpoint_id,
                        "outcome": "UNEXECUTED",
                        "verified": False,
                        "latency_s": None,
                        "photo_path": "",
                        "photo_sha256": "",
                    }
                )
                continue
            outcome = str(row["outcome"])
            verified = bool(row["verified"])
            if outcome == "ARRIVED_CAPTURED":
                arrived_count += 1
                if verified and (not cp.require_photo or bool(row["photo_path"])):
                    qualified_photo_count += 1
                elif cp.require_photo:
                    missing_photo_count += 1
            elif outcome == "SKIPPED_APPROVED":
                skipped_count += 1
                if cp.require_photo:
                    missing_photo_count += 1
            elif outcome == "ANOMALY_REVIEW":
                anomaly_count += 1
                failed_count += 1
                missing_photo_count += 1
            else:
                failed_count += 1
                if outcome == "FAILED_PHOTO_MISSING" or cp.require_photo:
                    missing_photo_count += 1

            items.append(
                {
                    "visit_index": idx,
                    "checkpoint_id": cp.checkpoint_id,
                    "outcome": outcome,
                    "verified": verified,
                    "latency_s": self._visit_latency_s.get(idx),
                    "photo_path": str(row["photo_path"]),
                    "photo_sha256": str(row["photo_sha256"]),
                    "detail": str(row["detail"]),
                }
            )

        report = {
            "run_id": self.run_id,
            "route_id": self.route.route_id,
            "route_revision": self.route.revision,
            "final_map_version": self.route.map_version,
            "floor_id": self.route.floor_id,
            "planned_count": planned,
            "arrived_count": arrived_count,
            "qualified_photo_count": qualified_photo_count,
            "failed_count": failed_count,
            "skipped_approved_count": skipped_count,
            "anomaly_review_count": anomaly_count,
            "missing_photo_count": missing_photo_count,
            "takeover_count": takeover_count,
            "all_five_succeeded": (
                arrived_count == planned
                and qualified_photo_count == planned
                and anomaly_count == 0
            ),
            "zero_takeover": takeover_count == 0,
            "checkpoints": items,
        }
        _atomic_write_bytes(
            self.run_evidence_dir / "report.json",
            json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8"),
        )
        md_lines = [
            f"# Patrol Mission Report `{self.run_id}`",
            "",
            f"- Route: `{self.route.route_id}` (rev `{self.route.revision}`)",
            f"- Map Version / Floor: `{self.route.map_version}` / `{self.route.floor_id}`",
            f"- Arrived: `{arrived_count}/{planned}` | Qualified Photos: `{qualified_photo_count}/{planned}`",
            f"- Failed: `{failed_count}` | Approved Skips: `{skipped_count}` | Takeovers: `{takeover_count}`",
            "",
            "| Visit | Checkpoint | Outcome | Verified | SHA-256 |",
            "|---|---|---|---|---|",
        ]
        for it in items:
            sha_short = it["photo_sha256"][:12] if it["photo_sha256"] else "-"
            md_lines.append(
                f"| {it['visit_index']} | `{it['checkpoint_id']}` | `{it['outcome']}` | `{it['verified']}` | `{sha_short}` |"
            )
        _atomic_write_bytes(
            self.run_evidence_dir / "report.md",
            ("\n".join(md_lines) + "\n").encode("utf-8"),
        )
        return report


def _extract_rgb_bytes(msg) -> bytes | None:
    import numpy as np

    enc = msg.encoding.lower()
    h, w = int(msg.height), int(msg.width)
    if h <= 0 or w <= 0:
        return None
    if enc == "rgb8":
        arr = np.ndarray((h, w, 3), dtype=np.uint8, buffer=msg.data, strides=(msg.step, 3, 1))
        return arr.copy().tobytes()
    if enc == "bgr8":
        arr = np.ndarray((h, w, 3), dtype=np.uint8, buffer=msg.data, strides=(msg.step, 3, 1))
        return arr[:, :, ::-1].copy().tobytes()
    if enc == "rgba8":
        arr = np.ndarray((h, w, 4), dtype=np.uint8, buffer=msg.data, strides=(msg.step, 4, 1))
        return arr[:, :, :3].copy().tobytes()
    if enc == "bgra8":
        arr = np.ndarray((h, w, 4), dtype=np.uint8, buffer=msg.data, strides=(msg.step, 4, 1))
        return arr[:, :, 2::-1].copy().tobytes()
    if enc == "mono8":
        arr = np.ndarray((h, w), dtype=np.uint8, buffer=msg.data, strides=(msg.step, 1))
        return np.repeat(arr[:, :, None], 3, axis=2).tobytes()
    return None


def run_ros_node(args: Sequence[str] | None = None, run_now: bool = False) -> None:
    import rclpy
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
    from rclpy.task import Future
    from rclpy.duration import Duration
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.time import Time
    from nav_msgs.msg import Odometry
    from relnav_msgs.msg import ExecutionStatus, LocalizationStatus, SemanticGoalConstraint
    from sensor_msgs.msg import Image
    from std_srvs.srv import SetBool, Trigger
    from relnav_msgs.srv import PatrolOperation
    import tf2_ros

    rclpy.init(args=args)

    class PatrolRosNode(Node):
        def __init__(self) -> None:
            super().__init__("relnav_patrol_node")
            self._engine = None
            self._stop_result = None
            self._max_disambig = int(self.declare_parameter("max_disambig_attempts", 2).value)
            self._multi_floor = bool(self.declare_parameter("multi_floor", False).value)
            # Default callback group serializes operator requests with the ledger and timer.
            for op in ("pause", "resume", "takeover", "release_takeover", "retry", "status"):
                self.create_service(Trigger, "~/" + op, self._operation(op))
            self.create_service(PatrolOperation, "~/approve_skip", self._operation("approve_skip"))
            route_path = self.declare_parameter("route_path", "").value
            if not route_path:
                if self.declare_parameter("run_immediately", run_now).value:
                    raise RuntimeError("run_immediately requires a patrol route")
                self._ledger = None
                self.get_logger().warn("No patrol_route_path supplied. Idle until relaunched with a route.")
                return
            db_path = self.declare_parameter(
                "ledger_db_path", ".runtime/patrol/ledger/patrol.sqlite3"
            ).value
            self._evidence_dir = self.declare_parameter(
                "evidence_dir", ".runtime/patrol/evidence"
            ).value
            self._slot = self.declare_parameter("scheduled_slot", "").value
            self._immediate = self.declare_parameter("run_immediately", run_now).value
            expected_count = int(self.declare_parameter("expected_checkpoint_count", 0).value)
            image_topic = self.declare_parameter(
                "image_topic", "/go2/camera/color/image_raw"
            ).value
            odom_topic = self.declare_parameter("odom_topic", "/relnav/odom_base").value
            self._map_frame = self.declare_parameter("map_frame_id", "map").value
            self._base_frame = self.declare_parameter("base_frame_id", "base_link").value

            self._route = load_patrol_route(
                route_path,
                expected_checkpoint_count=expected_count if expected_count > 0 else None,
            )
            self._ledger = PatrolLedger(db_path)
            self._max_replans = int(self.declare_parameter("max_blockage_replans", 3).value)
            self._engine: PatrolEngine | None = None
            self._last_slot = None
            self._session_id = 0
            self._stop_request = None
            self._stop_result = None
            self._stop_idle = False

            self._tf_buffer = tf2_ros.Buffer()
            self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)
            self._latest_frame: CameraFrame | None = None
            self._stationary = StationaryWindow()

            volatile_qos = QoSProfile(
                depth=5,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE,
            )
            self._pub_goal = self.create_publisher(
                SemanticGoalConstraint, "/relnav/goal_constraint", volatile_qos
            )

            self.create_subscription(
                LocalizationStatus,
                "/relnav/localization_status",
                self._on_loc,
                QoSProfile(
                    depth=1,
                    reliability=ReliabilityPolicy.RELIABLE,
                    durability=DurabilityPolicy.VOLATILE,
                ),
            )
            self.create_subscription(
                ExecutionStatus, "/relnav/execution_status", self._on_status, volatile_qos
            )
            self.create_subscription(
                Image, image_topic, self._on_image, qos_profile_sensor_data
            )
            self.create_subscription(
                Odometry, odom_topic, self._on_odom, qos_profile_sensor_data
            )
            route = self._route
            unfinished = self._ledger.find_unfinished_run(
                route.route_id, route.revision, route.map_version
            )
            if self._immediate and not self._slot:
                self._slot = "manual-" + dt.datetime.now(dt.timezone.utc).isoformat()
            if unfinished:
                self._last_slot = self._slot or scheduled_slot_for(route, dt.datetime.now(dt.timezone.utc))
                self._start_run(unfinished)
            self.create_timer(0.2, self._on_tick)
            # The service awaits callbacks from the default group on the same executor.
            self.create_service(
                SetBool, "~/stop_for_map_change", self._stop_for_map_change,
                callback_group=MutuallyExclusiveCallbackGroup(),
            )

        def _operation(self, op):
            def handle(request, response):
                engine = self._engine
                if engine is None or engine.is_finished or self._stop_result is not None:
                    response.message = "No active patrol or map change pending"
                    return response
                try:
                    if op == "approve_skip":
                        if request.run_id != engine.run_id or not request.reason.strip():
                            raise ValueError("Current run_id and review reason required")
                        engine.approve_skip(request.visit_index, request.reason, time.monotonic())
                    elif op != "status":
                        getattr(engine, op)("ROS " + op, time.monotonic())
                    response.message = json.dumps(dict(run_id=engine.run_id, visit_index=engine.current_visit_index,
                        paused=engine._paused, taken_over=engine._taken_over))
                    response.success = True
                except (ValueError, sqlite3.Error) as exc:
                    response.message = str(exc)
                return response
            return handle

        async def _stop_for_map_change(self, request, response):
            if not self._session_id or self._stop_request is not None:
                response.message = "No bound session or stop already in progress"
                return response
            # Inspect the local launch and map root before committing a stop.
            if not request.data:
                response.success = True
                response.message = str(os.getppid())
                return response
            route = self._route
            self._stop_request = GoalCommand(
                self._ledger.allocate_request_id(), self._session_id, route.map_version,
                route.floor_id, ACTION_STOP, -1, "", 0.0, 0.0, 0.0, 0.0, "Map change"
            )
            self._stop_idle = False
            self._stop_deadline = time.monotonic() + 5.0
            self._stop_result = Future()
            self._publish_goal(self._stop_request)
            failure = await self._stop_result
            if failure:
                # Permit another explicit STOP, but never resume motion on an unconfirmed stop.
                self._stop_request = None
            elif self._engine is not None:
                self._ledger.stop_for_map_change(self._engine.run_id, time.monotonic())
            response.success = not failure
            response.message = failure or str(os.getppid())
            return response

        def _start_run(self, run_id: str) -> None:
            route = self._route
            self._engine = PatrolEngine(
                route=route,
                ledger=self._ledger,
                evidence_dir=self._evidence_dir,
                run_id=run_id,
                dispatch_fn=self._publish_goal,
                pose_lookup_fn=self._lookup_pose_at_ns,
                settled_fn=self._is_settled,
                frame_fn=lambda: self._latest_frame,
                max_blockage_replans=self._max_replans,
                max_disambig_attempts=self._max_disambig,
                multi_floor=self._multi_floor,
            )
            self.get_logger().info(
                f"Patrol run '{run_id}' bound to map_version='{route.map_version}' floor='{route.floor_id}'"
            )

        def _ros_now_ns(self) -> int:
            return int(self.get_clock().now().nanoseconds)

        def _publish_goal(self, cmd: GoalCommand) -> None:
            msg = SemanticGoalConstraint()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self._map_frame
            msg.action_type = cmd.action_type
            msg.request_id = cmd.request_id
            msg.session_id = cmd.session_id
            msg.map_version = cmd.map_version
            msg.floor_id = cmd.floor_id
            msg.submap_id = cmd.submap_id
            msg.goal_pose_map.position.x = cmd.x_m
            msg.goal_pose_map.position.y = cmd.y_m
            msg.goal_pose_map.position.z = cmd.z_m
            half = 0.5 * cmd.yaw_rad
            msg.goal_pose_map.orientation.z = math.sin(half)
            msg.goal_pose_map.orientation.w = math.cos(half)
            msg.reason_summary = cmd.reason_summary
            self._pub_goal.publish(msg)

        def _lookup_pose_at_ns(
            self, stamp_ns: int
        ) -> tuple[float, float, float, float] | None:
            try:
                tf_msg = self._tf_buffer.lookup_transform(
                    self._map_frame,
                    self._base_frame,
                    Time(nanoseconds=stamp_ns),
                    timeout=Duration(seconds=0.05),
                )
            except Exception:
                try:
                    tf_msg = self._tf_buffer.lookup_transform(
                        self._map_frame, self._base_frame, Time()
                    )
                except Exception:
                    return None
                tf_stamp_ns = (
                    int(tf_msg.header.stamp.sec) * 1_000_000_000
                    + int(tf_msg.header.stamp.nanosec)
                )
                if tf_stamp_ns <= 0 or abs(tf_stamp_ns - stamp_ns) > 250_000_000:
                    return None
            t = tf_msg.transform.translation
            q = tf_msg.transform.rotation
            siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
            cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            return (float(t.x), float(t.y), float(t.z), math.atan2(siny_cosp, cosy_cosp))

        def _is_settled(self) -> bool:
            return self._stationary.settled(time.monotonic(), self._ros_now_ns())

        def _on_odom(self, msg: Odometry) -> None:
            twist = msg.twist.twist
            self._stationary.observe(
                Time.from_msg(msg.header.stamp).nanoseconds, self._ros_now_ns(), time.monotonic(),
                math.hypot(twist.linear.x, twist.linear.y), twist.angular.z,
            )

        def _on_image(self, msg: Image) -> None:
            rgb = _extract_rgb_bytes(msg)
            if rgb is None:
                return
            stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(
                msg.header.stamp.nanosec
            )
            self._latest_frame = CameraFrame(
                stamp_ns=stamp_ns,
                width=int(msg.width),
                height=int(msg.height),
                rgb_bytes=rgb,
            )

        def _on_loc(self, msg: LocalizationStatus) -> None:
            if msg.map_version == self._route.map_version and self._route.accepts_floor(msg.floor_id):
                self._session_id = max(self._session_id, msg.session_id)
            if self._engine is None:
                return
            stamp_s = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
            self._engine.on_localization(
                LocalizationSnapshot(
                    session_id=int(msg.session_id),
                    map_version=str(msg.map_version),
                    floor_id=str(msg.floor_id),
                    state=int(msg.state),
                    valid=bool(msg.valid),
                    stamp_s=stamp_s,
                    submap_id=str(msg.submap_id),
                ),
                mono_s=time.monotonic(),
            )

        def _on_status(self, msg: ExecutionStatus) -> None:
            stop = self._stop_request
            if self._stop_result is not None:
                if (stop is not None and not self._stop_result.done() and msg.request_id == stop.request_id
                        and msg.session_id == stop.session_id and msg.map_version == stop.map_version):
                    if msg.status == STATUS_IDLE and not self._stop_idle:
                        self._stationary = StationaryWindow(self._ros_now_ns())
                        self._stop_idle = True
                    elif msg.status in (STATUS_REJECTED, STATUS_TIMEOUT, STATUS_SYSTEM_FAULT):
                        self._stop_result.set_result(msg.detail or "Stop not confirmed")
                return
            if self._engine is None:
                return
            self._engine.on_execution_status(
                ExecutionEvent(
                    request_id=int(msg.request_id),
                    session_id=int(msg.session_id),
                    map_version=str(msg.map_version),
                    status=int(msg.status),
                    detail=str(msg.detail),
                ),
                mono_s=time.monotonic(),
                ros_now_ns=self._ros_now_ns(),
            )

        def _on_tick(self) -> None:
            if self._stop_result is not None:
                if self._stop_result.done():
                    return
                if time.monotonic() >= self._stop_deadline or self._session_id != self._stop_request.session_id:
                    self._stop_result.set_result("Missing fresh IDLE or settled odometry in stop session")
                elif self._stop_idle and self._is_settled():
                    self._stop_result.set_result("")
                return
            if self._engine is None:
                slot = self._slot or scheduled_slot_for(self._route, dt.datetime.now(dt.timezone.utc))
                if not slot or slot == self._last_slot:
                    return
                self._last_slot = slot
                run_id = self._ledger.ensure_mission_run(
                    self._route, slot, start_reason="manual" if self._immediate else "scheduled"
                )
                if self._ledger.find_unfinished_run(
                    self._route.route_id, self._route.revision, self._route.map_version
                ) != run_id:
                    return
                self._start_run(run_id)
            self._engine.step(mono_s=time.monotonic(), ros_now_ns=self._ros_now_ns())
            if self._engine.is_finished:
                report = self._engine.generate_report()
                self._engine = None
                self.get_logger().info(
                    f"Patrol completed: arrived={report['arrived_count']}/{report['planned_count']} "
                    f"photos={report['qualified_photo_count']}/{report['planned_count']}"
                )

    node = PatrolRosNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node._ledger is not None:
            node._ledger.close()
        node.destroy_node()
        rclpy.try_shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--validate-route", default="")
    parser.add_argument("--run-now", action="store_true")
    known, ros_args = parser.parse_known_args()
    if known.validate_route:
        route = load_patrol_route(known.validate_route, expected_checkpoint_count=None)
        print(
            f"Valid patrol route '{route.route_id}' rev={route.revision} "
            f"map_version={route.map_version} checkpoints={len(route.checkpoints)}"
        )
        return
    run_ros_node(ros_args, run_now=known.run_now)


if __name__ == "__main__":
    main()
