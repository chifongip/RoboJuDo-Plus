"""Velocity tracking error and stopping distance analysis (aligned with unitree_rl_mjlab eval.py)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .storage import EvalTrace


@dataclass
class Segment:
    """One selected evaluation time window in seconds."""

    id: str
    label: str
    t_start: float
    t_end: float
    kind: str = "steady"  # "steady" (velocity tracking) or "stopping" (stopping distance)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def suggest_steady_segments(
    trace: EvalTrace,
    *,
    margin_s: float = 0.4,
    min_duration_s: float = 1.0,
    cmd_eps: float = 1e-3,
) -> list[dict[str, Any]]:
    """Suggest steady-state RL segments where velocity commands stay constant.

    Excludes startup/acceleration and deceleration edges by trimming ``margin_s``
    from each plateau boundary.
    """
    n = len(trace.t_sec)
    if n < 2:
        return []

    cmd_mat = np.column_stack((trace.cmd_vx, trace.cmd_vy, trace.cmd_vyaw))
    cmd_norm = np.linalg.norm(cmd_mat, axis=1)
    moving = trace.rl_active & np.isfinite(cmd_norm) & (cmd_norm > cmd_eps)

    segments: list[dict[str, Any]] = []
    idx = 0
    seg_idx = 1
    while idx < n:
        if not moving[idx]:
            idx += 1
            continue
        ref = cmd_mat[idx]
        end = idx + 1
        while end < n and moving[end] and np.max(np.abs(cmd_mat[end] - ref)) <= cmd_eps:
            end += 1

        t_a = float(trace.t_sec[idx]) + margin_s
        t_b = float(trace.t_sec[end - 1]) - margin_s
        if t_b - t_a >= min_duration_s:
            segments.append(
                Segment(
                    id=f"seg_{seg_idx}",
                    label=f"steady_{seg_idx} ({ref[0]:+.2f}, {ref[1]:+.2f}, {ref[2]:+.2f})",
                    t_start=round(t_a, 3),
                    t_end=round(t_b, 3),
                    kind="steady",
                ).to_dict()
            )
            seg_idx += 1
        idx = end

    return segments


def suggest_stopping_segments(
    trace: EvalTrace,
    *,
    stop_window_s: float = 2.5,
    cmd_eps: float = 1e-3,
    min_duration_s: float = 0.3,
) -> list[dict[str, Any]]:
    """Suggest stopping segments starting when a non-zero RL command drops to zero."""
    n = len(trace.t_sec)
    if n < 2:
        return []

    cmd_mat = np.column_stack((trace.cmd_vx, trace.cmd_vy, trace.cmd_vyaw))
    cmd_norm = np.linalg.norm(cmd_mat, axis=1)
    moving = trace.rl_active & np.isfinite(cmd_norm) & (cmd_norm > cmd_eps)

    segments: list[dict[str, Any]] = []
    stop_idx = 1
    for i in range(1, n):
        if moving[i - 1] and trace.rl_active[i] and cmd_norm[i] <= cmd_eps:
            t_a = float(trace.t_sec[i])
            t_max = t_a + stop_window_s
            end = i
            while (
                end + 1 < n
                and trace.rl_active[end + 1]
                and cmd_norm[end + 1] <= cmd_eps
                and trace.t_sec[end + 1] <= t_max
            ):
                end += 1
            t_b = float(trace.t_sec[end])
            if t_b - t_a >= min_duration_s:
                segments.append(
                    Segment(
                        id=f"stop_{stop_idx}",
                        label=f"stop_{stop_idx}",
                        t_start=round(t_a, 3),
                        t_end=round(t_b, 3),
                        kind="stopping",
                    ).to_dict()
                )
                stop_idx += 1
    return segments


def compute_velocity_metrics_arrays(
    cmd: np.ndarray,
    actual: np.ndarray,
    valid: np.ndarray,
) -> dict[str, float]:
    """Compute velocity tracking error metrics matching unitree_rl_mjlab eval.py.

    Definitions from ``compute_velocity_metrics`` in ``eval.py``:
    - ``mae_vel_xy``: mean L2 norm of XY linear velocity error ``||actual_xy - cmd_xy||_2``
    - ``mae_ang_z``: mean absolute yaw angular velocity error ``|actual_yaw - cmd_yaw|``
    - ``mae_combined``: mean L2 norm of 3D twist error ``||[vx_err, vy_err, vyaw_err]||_2``
    """
    finite_mask = valid & np.isfinite(cmd).all(axis=1) & np.isfinite(actual).all(axis=1)
    if not np.any(finite_mask):
        return {
            "mae_vel_xy": float("nan"),
            "mae_ang_z": float("nan"),
            "mae_combined": float("nan"),
            "mae_vx": float("nan"),
            "mae_vy": float("nan"),
            "rmse_vel_xy": float("nan"),
            "rmse_ang_z": float("nan"),
        }

    error = actual[finite_mask] - cmd[finite_mask]  # (M, 3)
    err_xy_norm = np.linalg.norm(error[:, :2], axis=-1)
    err_ang_abs = np.abs(error[:, 2])
    err_comb_norm = np.linalg.norm(error, axis=-1)

    return {
        "mae_vel_xy": float(np.mean(err_xy_norm)),
        "mae_ang_z": float(np.mean(err_ang_abs)),
        "mae_combined": float(np.mean(err_comb_norm)),
        "mae_vx": float(np.mean(np.abs(error[:, 0]))),
        "mae_vy": float(np.mean(np.abs(error[:, 1]))),
        "rmse_vel_xy": float(np.sqrt(np.mean(err_xy_norm**2))),
        "rmse_ang_z": float(np.sqrt(np.mean(error[:, 2] ** 2))),
    }


def compute_xy_displacement(
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    valid: np.ndarray,
) -> float:
    """Compute Euclidean XY displacement between first and last valid samples in a window.

    Matches ``compute_stopping_metrics`` in ``eval.py`` when applied to a stopping segment.
    """
    finite_idx = np.flatnonzero(valid & np.isfinite(pos_x) & np.isfinite(pos_y))
    if len(finite_idx) < 2:
        return float("nan")
    i0, i1 = int(finite_idx[0]), int(finite_idx[-1])
    return float(math.hypot(float(pos_x[i1] - pos_x[i0]), float(pos_y[i1] - pos_y[i0])))


def _round_or_none(val: float, digits: int = 4) -> float | None:
    return round(val, digits) if math.isfinite(val) else None


def analyze_segments(trace: EvalTrace, segments: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate velocity tracking error and stopping distance across selected segments."""
    cmd_all = np.column_stack((trace.cmd_vx, trace.cmd_vy, trace.cmd_vyaw))
    act_all = np.column_stack((trace.act_vx, trace.act_vy, trace.act_vyaw))

    per_segment: list[dict[str, Any]] = []
    pooled_steady_mask = np.zeros(len(trace.t_sec), dtype=bool)
    steady_metrics_list: list[dict[str, float]] = []
    stopping_distances: list[float] = []
    total_samples = 0
    total_valid_odom = 0
    total_duration_s = 0.0

    for i, seg in enumerate(segments):
        t_start = float(seg["t_start"])
        t_end = float(seg["t_end"])
        if t_end <= t_start:
            continue

        kind = str(seg.get("kind") or "steady").lower()
        if kind not in ("steady", "stopping"):
            kind = "steady"

        mask = (trace.t_sec >= t_start) & (trace.t_sec <= t_end)
        count = int(np.sum(mask))
        valid_mask = mask & trace.odom_valid & np.isfinite(cmd_all).all(axis=1) & np.isfinite(act_all).all(axis=1)
        valid_count = int(np.sum(valid_mask))
        duration = t_end - t_start

        total_samples += count
        total_valid_odom += valid_count
        total_duration_s += duration

        metrics = compute_velocity_metrics_arrays(cmd_all[mask], act_all[mask], trace.odom_valid[mask])
        xy_disp = compute_xy_displacement(trace.pos_x[mask], trace.pos_y[mask], trace.odom_valid[mask])

        if kind == "steady":
            pooled_steady_mask |= valid_mask
            if math.isfinite(metrics["mae_combined"]):
                steady_metrics_list.append(metrics)
        elif math.isfinite(xy_disp):
            stopping_distances.append(xy_disp)

        mean_cmd = np.nanmean(cmd_all[mask], axis=0) if count > 0 else np.zeros(3)
        mean_act = np.nanmean(act_all[valid_mask], axis=0) if valid_count > 0 else np.full(3, np.nan)

        per_segment.append(
            {
                "id": str(seg.get("id", f"seg_{i + 1}")),
                "label": str(seg.get("label", f"segment_{i + 1}")),
                "kind": kind,
                "t_start": round(t_start, 3),
                "t_end": round(t_end, 3),
                "duration_s": round(duration, 3),
                "sample_count": count,
                "valid_odom_count": valid_count,
                "mean_cmd_vx": round(float(mean_cmd[0]), 4),
                "mean_cmd_vy": round(float(mean_cmd[1]), 4),
                "mean_cmd_vyaw": round(float(mean_cmd[2]), 4),
                "mean_act_vx": _round_or_none(float(mean_act[0]), 4),
                "mean_act_vy": _round_or_none(float(mean_act[1]), 4),
                "mean_act_vyaw": _round_or_none(float(mean_act[2]), 4),
                "mae_vel_xy": _round_or_none(metrics["mae_vel_xy"], 4),
                "mae_ang_z": _round_or_none(metrics["mae_ang_z"], 4),
                "mae_combined": _round_or_none(metrics["mae_combined"], 4),
                "mae_vx": _round_or_none(metrics["mae_vx"], 4),
                "mae_vy": _round_or_none(metrics["mae_vy"], 4),
                "rmse_vel_xy": _round_or_none(metrics["rmse_vel_xy"], 4),
                "rmse_ang_z": _round_or_none(metrics["rmse_ang_z"], 4),
                "xy_displacement_m": _round_or_none(xy_disp, 4),
                "stopping_distance": _round_or_none(xy_disp, 4) if kind == "stopping" else None,
            }
        )

    # Aggregate across steady segments (equal segment weight as in eval.py) and pooled samples
    agg_mean: dict[str, float | None] = {}
    for key in ("mae_vel_xy", "mae_ang_z", "mae_combined"):
        vals = [m[key] for m in steady_metrics_list if math.isfinite(m[key])]
        agg_mean[key] = _round_or_none(sum(vals) / len(vals), 4) if vals else None

    pooled_metrics = compute_velocity_metrics_arrays(
        cmd_all[pooled_steady_mask],
        act_all[pooled_steady_mask],
        trace.odom_valid[pooled_steady_mask],
    )
    mean_stop_dist = (
        _round_or_none(sum(stopping_distances) / len(stopping_distances), 4) if stopping_distances else None
    )

    return {
        "status": "ok",
        "method": "unitree_rl_mjlab/eval.py (MAE vel_xy / ang_z / combined + XY stopping_distance)",
        "robot": trace.metadata.get("robot", "unknown"),
        "robot_variant": trace.metadata.get("robot_variant", trace.metadata.get("robot", "unknown")),
        "odom_source": trace.odom_source,
        "num_segments": len(per_segment),
        "num_steady_segments": len(steady_metrics_list),
        "num_stopping_segments": len(stopping_distances),
        "total_duration_s": round(total_duration_s, 3),
        "total_samples": total_samples,
        "total_valid_odom": total_valid_odom,
        "mae_vel_xy": agg_mean["mae_vel_xy"],
        "mae_ang_z": agg_mean["mae_ang_z"],
        "mae_combined": agg_mean["mae_combined"],
        "pooled_mae_vel_xy": _round_or_none(pooled_metrics["mae_vel_xy"], 4),
        "pooled_mae_ang_z": _round_or_none(pooled_metrics["mae_ang_z"], 4),
        "pooled_mae_combined": _round_or_none(pooled_metrics["mae_combined"], 4),
        "stopping_distance": mean_stop_dist,
        "segments": per_segment,
    }
