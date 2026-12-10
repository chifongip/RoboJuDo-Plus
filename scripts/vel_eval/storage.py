"""Streaming recorder and offline loader for velocity tracking evaluation runs."""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import msgpack
import numpy as np

from .kinematics import (
    X2_TORSO_TO_ODIN_IMU_RPY,
    X2_TORSO_TO_ODIN_IMU_XYZ,
    quat_to_yaw,
    reconstruct_x2_pelvis_trajectory,
    x2_default_extrinsics,
)


@dataclass
class EvalTrace:
    """Unified offline timeline aligned to the 50 Hz policy/command grid."""

    run_dir: Path
    metadata: dict[str, Any]
    t_sec: np.ndarray
    mono_ns: np.ndarray
    timestep: np.ndarray
    mode: list[str]
    rl_active: np.ndarray
    cmd_vx: np.ndarray
    cmd_vy: np.ndarray
    cmd_vyaw: np.ndarray
    cmd_height: np.ndarray
    cmd_waist_yaw: np.ndarray
    act_vx: np.ndarray
    act_vy: np.ndarray
    act_vyaw: np.ndarray
    imu_vyaw: np.ndarray
    pos_x: np.ndarray
    pos_y: np.ndarray
    pos_z: np.ndarray
    yaw_rad: np.ndarray
    odom_valid: np.ndarray
    odom_age_ms: np.ndarray
    odom_count: int
    odom_rate_hz: float
    odom_source: str


class EvalRunWriter:
    """Asynchronous writer for dual-stream (telemetry + odom) evaluation logs."""

    def __init__(self, base_dir: str | Path, metadata: dict[str, Any], run_name: str | None = None):
        timestamp = time.strftime("%y%m%d-%H%M%S")
        robot = str(metadata.get("robot_variant") or metadata.get("robot") or "unknown").lower()
        folder_name = f"{robot}_{timestamp}"
        if run_name:
            safe_suffix = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in run_name)
            folder_name = f"{folder_name}_{safe_suffix}"

        self.run_dir = Path(base_dir) / folder_name
        os.makedirs(self.run_dir, exist_ok=True)
        self.meta_file = self.run_dir / "metadata.json"
        self.trace_file = self.run_dir / "trace.msgpack"

        self.metadata = dict(metadata)
        self.metadata.setdefault("schema_version", 1)
        self.metadata.setdefault("created_at", time.strftime("%Y-%m-%dT%H:%M:%S"))
        self.metadata.setdefault("extrinsics", x2_default_extrinsics())
        self._write_metadata()

        self.telemetry_count = 0
        self.odom_count = 0
        self.dropped_count = 0
        self._first_mono_ns: int | None = None
        self._last_mono_ns: int | None = None

        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=16384)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._thread.start()

    def _write_metadata(self) -> None:
        with open(self.meta_file, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2, ensure_ascii=False)

    def update_metadata(self, updates: dict[str, Any]) -> None:
        self.metadata.update(updates)
        self._write_metadata()

    def _track_timestamp(self, mono_ns: int) -> None:
        if self._first_mono_ns is None or mono_ns < self._first_mono_ns:
            self._first_mono_ns = mono_ns
        if self._last_mono_ns is None or mono_ns > self._last_mono_ns:
            self._last_mono_ns = mono_ns

    def write_telemetry(self, sample: dict[str, Any]) -> None:
        record = dict(sample)
        record["stream"] = "telemetry"
        mono_ns = int(record.get("mono_ns") or time.monotonic_ns())
        self._track_timestamp(mono_ns)
        self.telemetry_count += 1
        try:
            self._queue.put_nowait(record)
        except queue.Full:
            self.dropped_count += 1

    def write_odom(self, sample: dict[str, Any]) -> None:
        record = dict(sample)
        record["stream"] = "odom"
        mono_ns = int(record.get("mono_ns") or time.monotonic_ns())
        self._track_timestamp(mono_ns)
        self.odom_count += 1
        try:
            self._queue.put_nowait(record)
        except queue.Full:
            self.dropped_count += 1

    def _writer_loop(self) -> None:
        with open(self.trace_file, "ab") as f:
            f.write(b"")
            pending = 0
            while not self._stop_event.is_set() or not self._queue.empty():
                try:
                    item = self._queue.get(timeout=0.1)
                except queue.Empty:
                    if pending > 0:
                        f.flush()
                        pending = 0
                    continue
                packed = msgpack.packb(item, use_bin_type=True)
                if packed:
                    f.write(packed)
                    pending += 1
                if pending >= 100:
                    f.flush()
                    pending = 0
                self._queue.task_done()
            f.flush()
            os.fsync(f.fileno())

    def close(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
        duration_s = 0.0
        if self._first_mono_ns is not None and self._last_mono_ns is not None:
            duration_s = max(0.0, (self._last_mono_ns - self._first_mono_ns) * 1e-9)
        self.metadata["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.metadata["telemetry_count"] = self.telemetry_count
        self.metadata["odom_count"] = self.odom_count
        self.metadata["dropped_count"] = self.dropped_count
        self.metadata["duration_s"] = round(duration_s, 3)
        self._write_metadata()


def list_runs(base_dir: str | Path) -> list[Path]:
    """List recorded evaluation run folders sorted newest first."""
    root = Path(base_dir)
    if not root.exists():
        return []
    runs = [
        p for p in root.iterdir() if p.is_dir() and (p / "trace.msgpack").exists() and (p / "metadata.json").exists()
    ]
    runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return runs


@lru_cache(maxsize=4)
def _read_trace_records_cached(
    trace_file_str: str,
    mtime_ns: int,
    file_size: int,
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    del mtime_ns, file_size
    telemetry_rows: list[dict[str, Any]] = []
    odom_rows: list[dict[str, Any]] = []
    with open(trace_file_str, "rb") as f:
        unpacker = msgpack.Unpacker(f, raw=False)
        for obj in unpacker:
            if not isinstance(obj, dict):
                continue
            stream = obj.get("stream")
            if stream == "odom":
                odom_rows.append(obj)
            else:
                telemetry_rows.append(obj)
    telemetry_rows.sort(key=lambda r: int(r.get("mono_ns", 0)))
    odom_rows.sort(key=lambda r: int(r.get("mono_ns", 0)))
    return tuple(telemetry_rows), tuple(odom_rows)


def _read_trace_records(trace_file: Path) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    stat = trace_file.stat()
    return _read_trace_records_cached(str(trace_file.resolve()), stat.st_mtime_ns, stat.st_size)


def load_run(run_dir: str | Path, *, smooth_window_s: float = 0.10) -> EvalTrace:
    """Load an evaluation run and align command + actual root velocity streams."""
    run_path = Path(run_dir)
    with open(run_path / "metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)

    telemetry_rows, odom_rows = _read_trace_records(run_path / "trace.msgpack")

    n = len(telemetry_rows)
    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return EvalTrace(
            run_dir=run_path,
            metadata=metadata,
            t_sec=empty,
            mono_ns=np.zeros(0, dtype=np.int64),
            timestep=np.zeros(0, dtype=np.int64),
            mode=[],
            rl_active=np.zeros(0, dtype=bool),
            cmd_vx=empty,
            cmd_vy=empty,
            cmd_vyaw=empty,
            cmd_height=empty,
            cmd_waist_yaw=empty,
            act_vx=empty,
            act_vy=empty,
            act_vyaw=empty,
            imu_vyaw=empty,
            pos_x=empty,
            pos_y=empty,
            pos_z=empty,
            yaw_rad=empty,
            odom_valid=np.zeros(0, dtype=bool),
            odom_age_ms=empty,
            odom_count=len(odom_rows),
            odom_rate_hz=0.0,
            odom_source=str(metadata.get("odom_source") or "unknown"),
        )

    mono_ns = np.array([int(r.get("mono_ns", 0)) for r in telemetry_rows], dtype=np.int64)
    t0_ns = int(mono_ns[0])
    if odom_rows:
        t0_ns = min(t0_ns, int(odom_rows[0].get("mono_ns", t0_ns)))
    t_sec = (mono_ns - t0_ns) * 1e-9

    timestep = np.array([int(r.get("timestep", i)) for i, r in enumerate(telemetry_rows)], dtype=np.int64)
    mode = [str(r.get("mode", "UNKNOWN")) for r in telemetry_rows]
    rl_active = np.array([bool(r.get("rl_active", False)) for r in telemetry_rows], dtype=bool)

    cmd_vx = np.full(n, np.nan, dtype=np.float64)
    cmd_vy = np.full(n, np.nan, dtype=np.float64)
    cmd_vyaw = np.full(n, np.nan, dtype=np.float64)
    cmd_height = np.full(n, np.nan, dtype=np.float64)
    cmd_waist_yaw = np.full(n, np.nan, dtype=np.float64)
    imu_vyaw = np.full(n, np.nan, dtype=np.float64)
    waist_pos = np.zeros((n, 3), dtype=np.float64)

    for i, row in enumerate(telemetry_rows):
        cmd = row.get("locomotion_command")
        if cmd is not None and len(cmd) >= 3:
            cmd_vx[i] = float(cmd[0])
            cmd_vy[i] = float(cmd[1])
            cmd_vyaw[i] = float(cmd[2])
            if len(cmd) >= 4:
                cmd_height[i] = float(cmd[3])
            if len(cmd) >= 5:
                cmd_waist_yaw[i] = float(cmd[4])
        else:
            cmd_vx[i] = 0.0
            cmd_vy[i] = 0.0
            cmd_vyaw[i] = 0.0

        ang_vel = row.get("base_ang_vel")
        if ang_vel is not None and len(ang_vel) >= 3:
            imu_vyaw[i] = float(ang_vel[2])

        w_names = row.get("waist_joint_names") or []
        w_vals = row.get("waist_dof_pos")
        if w_vals is not None and len(w_vals) == len(w_names):
            mapping = dict(zip(w_names, w_vals, strict=True))
            waist_pos[i, 0] = float(mapping.get("waist_yaw_joint", 0.0))
            waist_pos[i, 1] = float(mapping.get("waist_pitch_joint", 0.0))
            waist_pos[i, 2] = float(mapping.get("waist_roll_joint", 0.0))

    robot = str(metadata.get("robot") or telemetry_rows[0].get("robot") or "").lower()
    odom_source = str(metadata.get("odom_source") or ("odin1" if robot == "x2" else "unitree")).lower()

    act_vx = np.full(n, np.nan, dtype=np.float64)
    act_vy = np.full(n, np.nan, dtype=np.float64)
    act_vyaw = np.full(n, np.nan, dtype=np.float64)
    pos_x = np.full(n, np.nan, dtype=np.float64)
    pos_y = np.full(n, np.nan, dtype=np.float64)
    pos_z = np.full(n, np.nan, dtype=np.float64)
    yaw_rad = np.full(n, np.nan, dtype=np.float64)
    odom_valid = np.zeros(n, dtype=bool)
    odom_age_ms = np.full(n, np.nan, dtype=np.float64)
    odom_rate_hz = 0.0

    if odom_source == "odin1" or len(odom_rows) > 0:
        odom_t_sec = np.array([(int(r.get("mono_ns", t0_ns)) - t0_ns) * 1e-9 for r in odom_rows], dtype=np.float64)
        odom_pos = np.array([r.get("position", [0.0, 0.0, 0.0]) for r in odom_rows], dtype=np.float64)
        odom_quat = np.array([r.get("quaternion", [0.0, 0.0, 0.0, 1.0]) for r in odom_rows], dtype=np.float64)
        odom_valid_raw = np.array([bool(r.get("valid", True)) for r in odom_rows], dtype=bool)
        if len(odom_t_sec) >= 2:
            span = float(odom_t_sec[-1] - odom_t_sec[0])
            if span > 1e-6:
                odom_rate_hz = (len(odom_t_sec) - 1) / span

        extrinsics = metadata.get("extrinsics") or {}
        xyz = extrinsics.get("torso_to_odin_imu_xyz", X2_TORSO_TO_ODIN_IMU_XYZ)
        rpy = extrinsics.get("torso_to_odin_imu_rpy", X2_TORSO_TO_ODIN_IMU_RPY)

        recon = reconstruct_x2_pelvis_trajectory(
            t_tel_sec=t_sec,
            waist_dof_pos=waist_pos,
            odom_t_sec=odom_t_sec,
            odom_pos=odom_pos,
            odom_quat=odom_quat,
            odom_valid_raw=odom_valid_raw,
            torso_to_sensor_xyz=xyz,
            torso_to_sensor_rpy=rpy,
            smooth_window_s=smooth_window_s,
        )
        act_vx = recon["lin_vel_body"][:, 0]
        act_vy = recon["lin_vel_body"][:, 1]
        act_vyaw = recon["ang_vel_body"][:, 2]
        pos_x = recon["pelvis_pos"][:, 0]
        pos_y = recon["pelvis_pos"][:, 1]
        pos_z = recon["pelvis_pos"][:, 2]
        odom_valid = recon["valid"]
        odom_age_ms = recon["age_ms"]
        for i in range(n):
            if odom_valid[i]:
                yaw_rad[i] = quat_to_yaw(recon["pelvis_quat"][i])
    else:
        # G1 Unitree SDK / simulator telemetry carries base_lin_vel, base_pos, base_quat, base_ang_vel
        for i, row in enumerate(telemetry_rows):
            lin_vel = row.get("base_lin_vel")
            pos = row.get("base_pos")
            quat = row.get("base_quat")
            if lin_vel is not None and len(lin_vel) >= 3:
                arr = np.asarray(lin_vel, dtype=np.float64)
                if np.all(np.isfinite(arr)):
                    act_vx[i] = arr[0]
                    act_vy[i] = arr[1]
                    odom_valid[i] = True
            if np.isfinite(imu_vyaw[i]):
                act_vyaw[i] = imu_vyaw[i]
            if pos is not None and len(pos) >= 3:
                pos_x[i], pos_y[i], pos_z[i] = float(pos[0]), float(pos[1]), float(pos[2])
            if quat is not None and len(quat) >= 4:
                yaw_rad[i] = quat_to_yaw(np.asarray(quat, dtype=np.float64))
        odom_age_ms[:] = 0.0
        if len(t_sec) >= 2 and (t_sec[-1] - t_sec[0]) > 1e-6:
            odom_rate_hz = (len(t_sec) - 1) / float(t_sec[-1] - t_sec[0])

    return EvalTrace(
        run_dir=run_path,
        metadata=metadata,
        t_sec=t_sec,
        mono_ns=mono_ns,
        timestep=timestep,
        mode=mode,
        rl_active=rl_active,
        cmd_vx=cmd_vx,
        cmd_vy=cmd_vy,
        cmd_vyaw=cmd_vyaw,
        cmd_height=cmd_height,
        cmd_waist_yaw=cmd_waist_yaw,
        act_vx=act_vx,
        act_vy=act_vy,
        act_vyaw=act_vyaw,
        imu_vyaw=imu_vyaw,
        pos_x=pos_x,
        pos_y=pos_y,
        pos_z=pos_z,
        yaw_rad=yaw_rad,
        odom_valid=odom_valid,
        odom_age_ms=odom_age_ms,
        odom_count=len(odom_rows) if odom_source == "odin1" else int(np.sum(odom_valid)),
        odom_rate_hz=float(odom_rate_hz),
        odom_source=odom_source,
    )


def load_segments(run_dir: str | Path) -> list[dict[str, Any]]:
    """Load saved segment annotations from segments.json if present."""
    path = Path(run_dir) / "segments.json"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def save_segments(run_dir: str | Path, segments: list[dict[str, Any]]) -> Path:
    """Persist selected steady-state time segments alongside the run log."""
    path = Path(run_dir) / "segments.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(segments, f, indent=2, ensure_ascii=False)
    return path
