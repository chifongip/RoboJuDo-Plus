#!/usr/bin/env python3
"""Local browser UI (Plotly + Dash) for inspecting collected velocity logs and selecting steady-state segments."""

from __future__ import annotations

import argparse
import os
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

import numpy as np
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html
from plotly import graph_objects as go
from plotly.subplots import make_subplots
from vel_eval.analysis import analyze_segments, suggest_steady_segments, suggest_stopping_segments
from vel_eval.storage import EvalTrace, list_runs, load_run, load_segments, save_segments


def _contiguous_true_intervals(t_sec: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    n = len(t_sec)
    idx = 0
    while idx < n:
        if not mask[idx]:
            idx += 1
            continue
        end = idx
        while end < n and mask[end]:
            end += 1
        intervals.append((float(t_sec[idx]), float(t_sec[end - 1])))
        idx = end
    return intervals


def build_velocity_figure(
    trace: EvalTrace,
    segments: list[dict[str, Any]],
    *,
    rl_only: bool = False,
    show_imu_yaw: bool = True,
) -> go.Figure:
    """Build synchronized 3-axis velocity tracking plot with mode & segment shading."""
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=("Linear Velocity X (vx)", "Linear Velocity Y (vy)", "Angular Velocity Yaw (vyaw)"),
    )

    if len(trace.t_sec) == 0:
        fig.update_layout(height=680, template="plotly_white", title="No telemetry samples in selected run")
        return fig

    mask = trace.rl_active if rl_only else np.ones(len(trace.t_sec), dtype=bool)
    t = trace.t_sec[mask]
    cmd_vx = trace.cmd_vx[mask]
    cmd_vy = trace.cmd_vy[mask]
    cmd_vyaw = trace.cmd_vyaw[mask]
    act_vx = np.where(trace.odom_valid[mask], trace.act_vx[mask], np.nan)
    act_vy = np.where(trace.odom_valid[mask], trace.act_vy[mask], np.nan)
    act_vyaw = np.where(trace.odom_valid[mask], trace.act_vyaw[mask], np.nan)
    imu_vyaw = trace.imu_vyaw[mask]

    if len(t) == 0:
        fig.update_layout(height=680, template="plotly_white", title="No RL_DEFAULT samples in selected run")
        return fig

    # Row 1: vx
    fig.add_trace(
        go.Scatter(x=t, y=cmd_vx, name="cmd vx", mode="lines", line={"color": "#1f77b4", "dash": "dash", "width": 2}),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=t, y=act_vx, name="actual vx", mode="lines", line={"color": "#d62728", "width": 2}),
        row=1,
        col=1,
    )

    # Row 2: vy
    fig.add_trace(
        go.Scatter(x=t, y=cmd_vy, name="cmd vy", mode="lines", line={"color": "#1f77b4", "dash": "dash", "width": 2}),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=t, y=act_vy, name="actual vy", mode="lines", line={"color": "#d62728", "width": 2}),
        row=2,
        col=1,
    )

    # Row 3: vyaw
    fig.add_trace(
        go.Scatter(
            x=t, y=cmd_vyaw, name="cmd vyaw", mode="lines", line={"color": "#1f77b4", "dash": "dash", "width": 2}
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=t, y=act_vyaw, name="actual vyaw", mode="lines", line={"color": "#d62728", "width": 2}),
        row=3,
        col=1,
    )
    if show_imu_yaw and np.any(np.isfinite(imu_vyaw)):
        fig.add_trace(
            go.Scatter(
                x=t,
                y=imu_vyaw,
                name="imu gyro z",
                mode="lines",
                line={"color": "#ff7f0e", "dash": "dot", "width": 1.5},
            ),
            row=3,
            col=1,
        )

    # Shade RL_DEFAULT background intervals when viewing the full session
    if not rl_only:
        for t0, t1 in _contiguous_true_intervals(trace.t_sec, trace.rl_active):
            fig.add_vrect(
                x0=t0,
                x1=t1,
                fillcolor="rgba(31, 119, 180, 0.08)",
                line_width=0,
                layer="below",
            )

    # Shade user-selected segments (green=steady tracking, orange=stopping distance)
    for seg in segments:
        t0 = float(seg["t_start"])
        t1 = float(seg["t_end"])
        kind = str(seg.get("kind") or "steady").lower()
        label = str(seg.get("label") or seg.get("id") or "")
        if kind == "stopping":
            fill = "rgba(255, 127, 14, 0.20)"
            border = "rgba(255, 127, 14, 0.80)"
        else:
            fill = "rgba(44, 160, 44, 0.20)"
            border = "rgba(44, 160, 44, 0.75)"
        fig.add_vrect(
            x0=t0,
            x1=t1,
            fillcolor=fill,
            line={"color": border, "width": 1.5},
            annotation_text=label,
            annotation_position="top left",
            layer="below",
        )

    fig.update_yaxes(title_text="m/s", row=1, col=1)
    fig.update_yaxes(title_text="m/s", row=2, col=1)
    fig.update_yaxes(title_text="rad/s", row=3, col=1)
    fig.update_xaxes(title_text="Time (s)", row=3, col=1)

    fig.update_layout(
        height=720,
        template="plotly_white",
        dragmode="select",
        selectdirection="h",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.03, "xanchor": "left", "x": 0.0},
        margin={"l": 60, "r": 25, "t": 70, "b": 45},
    )
    return fig


def build_auxiliary_figure(trace: EvalTrace, segments: list[dict[str, Any]]) -> go.Figure:
    """Build 2D XY trajectory + posture/odom health secondary figure."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Root XY Trajectory (m)", "Posture Commands & Odom Age"),
        column_widths=[0.45, 0.55],
    )

    valid = trace.odom_valid & np.isfinite(trace.pos_x) & np.isfinite(trace.pos_y)
    if np.any(valid):
        fig.add_trace(
            go.Scatter(
                x=trace.pos_x[valid],
                y=trace.pos_y[valid],
                mode="lines",
                name="trajectory",
                line={"color": "#4c78a8", "width": 2},
            ),
            row=1,
            col=1,
        )
        for seg in segments:
            seg_mask = valid & (trace.t_sec >= float(seg["t_start"])) & (trace.t_sec <= float(seg["t_end"]))
            if np.any(seg_mask):
                kind = str(seg.get("kind") or "steady").lower()
                color = "#ff7f0e" if kind == "stopping" else "#2ca02c"
                fig.add_trace(
                    go.Scatter(
                        x=trace.pos_x[seg_mask],
                        y=trace.pos_y[seg_mask],
                        mode="lines",
                        name=str(seg.get("label") or seg.get("id") or "segment"),
                        line={"color": color, "width": 4},
                    ),
                    row=1,
                    col=1,
                )

    if len(trace.t_sec) > 0:
        if np.any(np.isfinite(trace.cmd_height)):
            fig.add_trace(
                go.Scatter(x=trace.t_sec, y=trace.cmd_height, mode="lines", name="height cmd (m)"),
                row=1,
                col=2,
            )
        if np.any(np.isfinite(trace.cmd_waist_yaw)):
            fig.add_trace(
                go.Scatter(x=trace.t_sec, y=trace.cmd_waist_yaw, mode="lines", name="waist yaw cmd (rad)"),
                row=1,
                col=2,
            )
        if np.any(np.isfinite(trace.odom_age_ms)):
            fig.add_trace(
                go.Scatter(
                    x=trace.t_sec,
                    y=trace.odom_age_ms / 1000.0,
                    mode="lines",
                    name="odom age (s)",
                    line={"dash": "dot"},
                ),
                row=1,
                col=2,
            )

    fig.update_xaxes(title_text="X (m)", row=1, col=1)
    fig.update_yaxes(title_text="Y (m)", scaleanchor="x", scaleratio=1, row=1, col=1)
    fig.update_xaxes(title_text="Time (s)", row=1, col=2)
    fig.update_layout(height=340, template="plotly_white", margin={"l": 55, "r": 25, "t": 45, "b": 40})
    return fig


def create_app(data_dir: str | Path) -> Dash:
    """Create the local Dash application for velocity tracking evaluation."""
    data_root = Path(data_dir)
    app = Dash(__name__, title="RoboJuDo Velocity Tracking Eval")

    def _run_options() -> list[dict[str, str]]:
        return [{"label": p.name, "value": str(p)} for p in list_runs(data_root)]

    initial_options = _run_options()
    initial_run = initial_options[0]["value"] if initial_options else None

    app.layout = html.Div(
        style={
            "fontFamily": "system-ui, -apple-system, sans-serif",
            "maxWidth": "1480px",
            "margin": "0 auto",
            "padding": "16px",
        },
        children=[
            html.H2("RoboJuDo Root Velocity Tracking Evaluation", style={"marginBottom": "8px"}),
            html.Div(
                style={
                    "display": "flex",
                    "gap": "12px",
                    "alignItems": "center",
                    "flexWrap": "wrap",
                    "marginBottom": "10px",
                },
                children=[
                    html.Div(
                        style={"minWidth": "340px", "flex": "1"},
                        children=[
                            html.Label("Recorded Run Folder:", style={"fontWeight": "600", "fontSize": "13px"}),
                            dcc.Dropdown(
                                id="run-dropdown", options=initial_options, value=initial_run, clearable=False
                            ),
                        ],
                    ),
                    html.Button(
                        "Refresh Runs",
                        id="refresh-runs-btn",
                        n_clicks=0,
                        style={"marginTop": "18px", "padding": "6px 12px"},
                    ),
                    html.Div(
                        style={"minWidth": "240px"},
                        children=[
                            html.Label("X2 Pose Diff Smoothing (s):", style={"fontWeight": "600", "fontSize": "13px"}),
                            dcc.Slider(
                                id="smooth-slider",
                                min=0.0,
                                max=0.30,
                                step=0.02,
                                value=0.10,
                                marks={0.0: "0", 0.1: "0.10", 0.2: "0.20", 0.3: "0.30"},
                            ),
                        ],
                    ),
                    dcc.Checklist(
                        id="view-options",
                        options=[
                            {"label": " RL_DEFAULT only", "value": "rl_only"},
                            {"label": " Show IMU gyro z", "value": "show_imu_yaw"},
                        ],
                        value=["show_imu_yaw"],
                        inline=True,
                        style={"marginTop": "18px"},
                    ),
                ],
            ),
            html.Div(
                id="run-summary",
                style={
                    "padding": "8px 12px",
                    "backgroundColor": "#f4f6f9",
                    "borderRadius": "6px",
                    "marginBottom": "10px",
                    "fontSize": "13px",
                },
            ),
            html.Div(
                style={"fontSize": "12px", "color": "#555", "marginBottom": "6px"},
                children=(
                    "Tip: Drag horizontally on any velocity plot to select a steady-state time range "
                    "[t_start, t_end], then click Add Segment."
                ),
            ),
            dcc.Graph(id="velocity-graph", config={"displaylogo": False}),
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "1.1fr 0.9fr", "gap": "16px", "marginTop": "12px"},
                children=[
                    html.Div(
                        style={"border": "1px solid #e0e0e0", "borderRadius": "8px", "padding": "12px"},
                        children=[
                            html.H4("Steady-State Segment Selection", style={"marginTop": 0, "marginBottom": "10px"}),
                            html.Div(
                                style={
                                    "display": "flex",
                                    "gap": "8px",
                                    "flexWrap": "wrap",
                                    "alignItems": "end",
                                    "marginBottom": "10px",
                                },
                                children=[
                                    html.Div(
                                        children=[
                                            html.Label("Start (s)", style={"display": "block", "fontSize": "12px"}),
                                            dcc.Input(
                                                id="seg-start-input", type="number", step=0.01, style={"width": "95px"}
                                            ),
                                        ]
                                    ),
                                    html.Div(
                                        children=[
                                            html.Label("End (s)", style={"display": "block", "fontSize": "12px"}),
                                            dcc.Input(
                                                id="seg-end-input", type="number", step=0.01, style={"width": "95px"}
                                            ),
                                        ]
                                    ),
                                    html.Div(
                                        style={"flex": "1", "minWidth": "140px"},
                                        children=[
                                            html.Label("Label", style={"display": "block", "fontSize": "12px"}),
                                            dcc.Input(
                                                id="seg-label-input",
                                                type="text",
                                                placeholder="e.g. walk_fwd_0.5",
                                                style={"width": "100%"},
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        style={"minWidth": "105px"},
                                        children=[
                                            html.Label("Kind", style={"display": "block", "fontSize": "12px"}),
                                            dcc.Dropdown(
                                                id="seg-kind-input",
                                                options=[
                                                    {"label": "steady", "value": "steady"},
                                                    {"label": "stopping", "value": "stopping"},
                                                ],
                                                value="steady",
                                                clearable=False,
                                                style={"fontSize": "13px"},
                                            ),
                                        ],
                                    ),
                                    html.Button(
                                        "Add Segment", id="add-seg-btn", n_clicks=0, style={"padding": "6px 12px"}
                                    ),
                                    html.Button(
                                        "Suggest Steady", id="auto-seg-btn", n_clicks=0, style={"padding": "6px 12px"}
                                    ),
                                    html.Button(
                                        "Suggest Stop", id="auto-stop-btn", n_clicks=0, style={"padding": "6px 12px"}
                                    ),
                                    html.Button(
                                        "Save Segments", id="save-seg-btn", n_clicks=0, style={"padding": "6px 12px"}
                                    ),
                                    html.Button("Clear", id="clear-seg-btn", n_clicks=0, style={"padding": "6px 10px"}),
                                ],
                            ),
                            dash_table.DataTable(
                                id="segments-table",
                                columns=[
                                    {"name": "ID", "id": "id", "editable": False},
                                    {"name": "Kind", "id": "kind", "editable": True},
                                    {"name": "Label", "id": "label", "editable": True},
                                    {"name": "t_start (s)", "id": "t_start", "type": "numeric", "editable": True},
                                    {"name": "t_end (s)", "id": "t_end", "type": "numeric", "editable": True},
                                ],
                                data=[],
                                editable=True,
                                row_deletable=True,
                                style_table={"maxHeight": "230px", "overflowY": "auto"},
                                style_cell={"fontSize": "13px", "padding": "6px"},
                            ),
                            html.Div(
                                id="segment-status", style={"marginTop": "8px", "fontSize": "12px", "color": "#2c662d"}
                            ),
                        ],
                    ),
                    html.Div(
                        style={"border": "1px solid #e0e0e0", "borderRadius": "8px", "padding": "12px"},
                        children=[
                            html.Div(
                                style={
                                    "display": "flex",
                                    "justifyContent": "space-between",
                                    "alignItems": "center",
                                    "marginBottom": "8px",
                                },
                                children=[
                                    html.H4("Velocity Tracking & Stopping Metrics", style={"margin": 0}),
                                    html.Button(
                                        "Run Analysis",
                                        id="analyze-btn",
                                        n_clicks=0,
                                        style={"padding": "6px 14px", "fontWeight": "600"},
                                    ),
                                ],
                            ),
                            html.Div(id="analysis-summary", style={"fontSize": "13px", "marginBottom": "8px"}),
                            dash_table.DataTable(
                                id="analysis-table",
                                columns=[
                                    {"name": "Label", "id": "label"},
                                    {"name": "Kind", "id": "kind"},
                                    {"name": "N", "id": "valid_odom_count"},
                                    {"name": "Cmd (vx, vy, vyaw)", "id": "mean_cmd"},
                                    {"name": "Act (vx, vy, vyaw)", "id": "mean_act"},
                                    {"name": "MAE XY (m/s)", "id": "mae_vel_xy"},
                                    {"name": "MAE Yaw (rad/s)", "id": "mae_ang_z"},
                                    {"name": "MAE Comb", "id": "mae_combined"},
                                    {"name": "XY Disp (m)", "id": "xy_displacement_m"},
                                ],
                                data=[],
                                style_table={"maxHeight": "230px", "overflowY": "auto"},
                                style_cell={"fontSize": "12px", "padding": "6px"},
                            ),
                        ],
                    ),
                ],
            ),
            dcc.Graph(id="aux-graph", config={"displaylogo": False}, style={"marginTop": "12px"}),
            dcc.Store(id="segments-store", data=[]),
        ],
    )

    @app.callback(
        Output("run-dropdown", "options"),
        Output("run-dropdown", "value"),
        Input("refresh-runs-btn", "n_clicks"),
        State("run-dropdown", "value"),
        prevent_initial_call=True,
    )
    def _refresh_runs(_n_clicks: int, current_value: str | None):
        options = _run_options()
        valid_values = {opt["value"] for opt in options}
        next_value = current_value if current_value in valid_values else (options[0]["value"] if options else None)
        return options, next_value

    @app.callback(
        Output("seg-start-input", "value"),
        Output("seg-end-input", "value"),
        Input("velocity-graph", "selectedData"),
        prevent_initial_call=True,
    )
    def _capture_selection(selected_data: dict[str, Any] | None):
        if not selected_data or "range" not in selected_data:
            return None, None
        x_range = selected_data["range"].get("x")
        if not x_range or len(x_range) != 2:
            return None, None
        t0, t1 = float(min(x_range)), float(max(x_range))
        return round(t0, 3), round(t1, 3)

    @app.callback(
        Output("segments-store", "data"),
        Output("segment-status", "children"),
        Input("run-dropdown", "value"),
        Input("add-seg-btn", "n_clicks"),
        Input("auto-seg-btn", "n_clicks"),
        Input("auto-stop-btn", "n_clicks"),
        Input("clear-seg-btn", "n_clicks"),
        Input("save-seg-btn", "n_clicks"),
        Input("segments-table", "data"),
        State("segments-store", "data"),
        State("seg-start-input", "value"),
        State("seg-end-input", "value"),
        State("seg-label-input", "value"),
        State("seg-kind-input", "value"),
        State("smooth-slider", "value"),
    )
    def _manage_segments(
        run_path: str | None,
        _add_clicks: int,
        _auto_clicks: int,
        _auto_stop_clicks: int,
        _clear_clicks: int,
        _save_clicks: int,
        table_data: list[dict[str, Any]],
        current_segments: list[dict[str, Any]],
        t_start: float | None,
        t_end: float | None,
        label: str | None,
        kind: str | None,
        smooth_window_s: float,
    ):
        trigger = ctx.triggered_id
        if trigger is None or trigger == "run-dropdown":
            if not run_path:
                return [], "No run directory selected."
            loaded = load_segments(run_path)
            for row in loaded:
                row.setdefault("kind", "steady")
            msg = (
                f"Loaded {len(loaded)} saved segment(s) from segments.json."
                if loaded
                else "Drag on plot to select segments."
            )
            return loaded, msg

        segments = list(current_segments or [])
        if trigger == "segments-table":
            cleaned = []
            for idx, row in enumerate(table_data or [], start=1):
                try:
                    a = float(row["t_start"])
                    b = float(row["t_end"])
                except (KeyError, TypeError, ValueError):
                    continue
                if b <= a:
                    continue
                row_kind = str(row.get("kind") or "steady").strip().lower()
                if row_kind not in ("steady", "stopping"):
                    row_kind = "steady"
                cleaned.append(
                    {
                        "id": str(row.get("id") or f"seg_{idx}"),
                        "kind": row_kind,
                        "label": str(row.get("label") or f"segment_{idx}"),
                        "t_start": round(a, 3),
                        "t_end": round(b, 3),
                    }
                )
            return cleaned, f"Updated segment table ({len(cleaned)} segment(s))."

        if trigger == "add-seg-btn":
            if t_start is None or t_end is None or float(t_end) <= float(t_start):
                return segments, "Invalid segment bounds: ensure t_end > t_start."
            next_idx = len(segments) + 1
            seg_kind = str(kind or "steady").lower()
            seg_label = (label or "").strip() or f"{seg_kind}_{next_idx}"
            segments.append(
                {
                    "id": f"seg_{next_idx}",
                    "kind": seg_kind,
                    "label": seg_label,
                    "t_start": round(float(t_start), 3),
                    "t_end": round(float(t_end), 3),
                }
            )
            return segments, f"Added [{seg_kind}] {seg_label} [{float(t_start):.3f}s, {float(t_end):.3f}s]."

        if trigger == "auto-seg-btn":
            if not run_path:
                return segments, "Select a run first."
            trace = load_run(run_path, smooth_window_s=float(smooth_window_s or 0.0))
            suggested = suggest_steady_segments(trace)
            stopping = [s for s in segments if s.get("kind") == "stopping"]
            return suggested + stopping, f"Auto-suggested {len(suggested)} steady-state segment(s)."

        if trigger == "auto-stop-btn":
            if not run_path:
                return segments, "Select a run first."
            trace = load_run(run_path, smooth_window_s=float(smooth_window_s or 0.0))
            suggested_stop = suggest_stopping_segments(trace)
            steady = [s for s in segments if s.get("kind", "steady") != "stopping"]
            return steady + suggested_stop, f"Auto-suggested {len(suggested_stop)} stopping segment(s)."

        if trigger == "clear-seg-btn":
            return [], "Cleared all segments."

        if trigger == "save-seg-btn":
            if not run_path:
                return segments, "Select a run first."
            out_path = save_segments(run_path, segments)
            return segments, f"Saved {len(segments)} segment(s) to {out_path.name}."

        return segments, ""

    @app.callback(
        Output("segments-table", "data"),
        Input("segments-store", "data"),
    )
    def _sync_table(segments: list[dict[str, Any]]):
        return segments or []

    @app.callback(
        Output("run-summary", "children"),
        Output("velocity-graph", "figure"),
        Output("aux-graph", "figure"),
        Input("run-dropdown", "value"),
        Input("smooth-slider", "value"),
        Input("view-options", "value"),
        Input("segments-store", "data"),
    )
    def _update_plots(
        run_path: str | None,
        smooth_window_s: float,
        view_options: list[str] | None,
        segments: list[dict[str, Any]],
    ):
        if not run_path:
            empty_fig = go.Figure().update_layout(template="plotly_white", title="No runs found under data directory")
            return f"No recorded runs found in {data_root.resolve()}", empty_fig, empty_fig

        trace = load_run(run_path, smooth_window_s=float(smooth_window_s or 0.0))
        opts = set(view_options or [])
        rl_only = "rl_only" in opts
        show_imu_yaw = "show_imu_yaw" in opts

        duration = float(trace.t_sec[-1] - trace.t_sec[0]) if len(trace.t_sec) >= 2 else 0.0
        rl_pct = 100.0 * float(np.mean(trace.rl_active)) if len(trace.rl_active) else 0.0
        odom_pct = 100.0 * float(np.mean(trace.odom_valid)) if len(trace.odom_valid) else 0.0
        robot = str(trace.metadata.get("robot", "?")).upper()
        variant = trace.metadata.get("robot_variant")
        dofs = trace.metadata.get("env_num_dofs")
        robot_label = f"{robot} ({variant})" if variant else (f"{robot} ({dofs} DoF)" if dofs else robot)
        cfg_name = trace.metadata.get("config_name") or "-"

        summary = (
            f"Robot: {robot_label} | Config: {cfg_name} | Odom: {trace.odom_source} ({trace.odom_rate_hz:.1f} Hz, "
            f"{odom_pct:.1f}% valid) | Duration: {duration:.2f}s | Samples: {len(trace.t_sec)} | "
            f"RL_DEFAULT: {rl_pct:.1f}%"
        )
        vel_fig = build_velocity_figure(trace, segments or [], rl_only=rl_only, show_imu_yaw=show_imu_yaw)
        aux_fig = build_auxiliary_figure(trace, segments or [])
        return summary, vel_fig, aux_fig

    @app.callback(
        Output("analysis-summary", "children"),
        Output("analysis-table", "data"),
        Input("analyze-btn", "n_clicks"),
        State("run-dropdown", "value"),
        State("segments-store", "data"),
        State("smooth-slider", "value"),
        prevent_initial_call=True,
    )
    def _run_analysis(
        _n_clicks: int,
        run_path: str | None,
        segments: list[dict[str, Any]],
        smooth_window_s: float,
    ):
        if not run_path:
            return "Select a run first.", []
        if not segments:
            return "Add at least one steady-state segment before running analysis.", []

        trace = load_run(run_path, smooth_window_s=float(smooth_window_s or 0.0))
        result = analyze_segments(trace, segments)

        def _fmt(val: float | None, unit: str = "") -> str:
            return f"{val:.4f}{unit}" if val is not None else "n/a"

        summary_parts = [
            f"Steady ({result['num_steady_segments']}): "
            f"mae_vel_xy={_fmt(result['mae_vel_xy'], ' m/s')}, "
            f"mae_ang_z={_fmt(result['mae_ang_z'], ' rad/s')}, "
            f"mae_combined={_fmt(result['mae_combined'])}",
            f"Pooled: mae_vel_xy={_fmt(result['pooled_mae_vel_xy'], ' m/s')}, "
            f"mae_ang_z={_fmt(result['pooled_mae_ang_z'], ' rad/s')}, "
            f"mae_combined={_fmt(result['pooled_mae_combined'])}",
        ]
        if result["stopping_distance"] is not None:
            summary_parts.append(
                f"Stopping ({result['num_stopping_segments']}): mean_dist={_fmt(result['stopping_distance'], ' m')}"
            )
        summary = " | ".join(summary_parts)

        rows = []
        for seg in result["segments"]:
            act_str = (
                f"({seg['mean_act_vx']:+.2f}, {seg['mean_act_vy']:+.2f}, {seg['mean_act_vyaw']:+.2f})"
                if seg["mean_act_vx"] is not None
                else "n/a"
            )
            rows.append(
                {
                    **seg,
                    "mean_cmd": f"({seg['mean_cmd_vx']:+.2f}, {seg['mean_cmd_vy']:+.2f}, {seg['mean_cmd_vyaw']:+.2f})",
                    "mean_act": act_str,
                }
            )
        return summary, rows

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch local browser UI for velocity evaluation.")
    parser.add_argument(
        "--data-dir",
        default="logs/vel_eval",
        help="Directory containing recorded velocity evaluation runs (default: logs/vel_eval).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8050, help="HTTP port (default: 8050).")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the local web browser on startup.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    app = create_app(args.data_dir)
    url = f"http://{args.host}:{args.port}"
    print(f"[eval_velocity_ui] Serving local UI at {url} (data_dir={Path(args.data_dir).resolve()})")

    if not args.no_browser and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):

        def _open():
            time.sleep(0.8)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    app.run(host=args.host, port=args.port, debug=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
