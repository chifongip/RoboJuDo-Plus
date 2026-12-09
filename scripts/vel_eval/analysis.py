"""Segment selection helpers and placeholder velocity-error analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .storage import EvalTrace


@dataclass
class Segment:
    """One selected steady-state time window in seconds."""

    id: str
    label: str
    t_start: float
    t_end: float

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
                ).to_dict()
            )
            seg_idx += 1
        idx = end

    return segments


def analyze_segments(trace: EvalTrace, segments: list[dict[str, Any]]) -> dict[str, Any]:
    """Placeholder evaluation hook for root velocity tracking error analysis.

    TODO: Replace placeholder fields with actual tracking error metrics
    (e.g., RMSE, MAE, bias, relative error, step-response lag).
    """
    per_segment: list[dict[str, Any]] = []
    total_samples = 0
    total_valid_odom = 0
    total_duration_s = 0.0

    for i, seg in enumerate(segments):
        t_start = float(seg["t_start"])
        t_end = float(seg["t_end"])
        if t_end <= t_start:
            continue

        mask = (trace.t_sec >= t_start) & (trace.t_sec <= t_end)
        count = int(np.sum(mask))
        valid_mask = mask & trace.odom_valid
        valid_count = int(np.sum(valid_mask))
        duration = t_end - t_start

        total_samples += count
        total_valid_odom += valid_count
        total_duration_s += duration

        mean_cmd = (
            [
                float(np.nanmean(trace.cmd_vx[mask])),
                float(np.nanmean(trace.cmd_vy[mask])),
                float(np.nanmean(trace.cmd_vyaw[mask])),
            ]
            if count > 0
            else [0.0, 0.0, 0.0]
        )

        per_segment.append(
            {
                "id": str(seg.get("id", f"seg_{i + 1}")),
                "label": str(seg.get("label", f"segment_{i + 1}")),
                "t_start": round(t_start, 3),
                "t_end": round(t_end, 3),
                "duration_s": round(duration, 3),
                "sample_count": count,
                "valid_odom_count": valid_count,
                "mean_cmd_vx": round(mean_cmd[0], 4),
                "mean_cmd_vy": round(mean_cmd[1], 4),
                "mean_cmd_vyaw": round(mean_cmd[2], 4),
                "tracking_error": "PLACEHOLDER (TODO)",
            }
        )

    return {
        "status": "placeholder",
        "message": "Analysis calculation is currently a placeholder. Segment selection and data alignment are ready.",
        "robot": trace.metadata.get("robot", "unknown"),
        "robot_variant": trace.metadata.get("robot_variant", trace.metadata.get("robot", "unknown")),
        "odom_source": trace.odom_source,
        "num_segments": len(per_segment),
        "total_duration_s": round(total_duration_s, 3),
        "total_samples": total_samples,
        "total_valid_odom": total_valid_odom,
        "segments": per_segment,
    }
