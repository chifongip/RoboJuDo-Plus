#!/usr/bin/env python3
"""Standalone data collector for G1 and X2 root velocity tracking evaluation.

Runs as a separate process from RoboJuDo's control loop:
- Subscribes to RoboJuDo's non-blocking ZMQ telemetry stream (command + state).
- On G1 (23-DOF or 29-DOF), records Unitree SDK odometry (base_lin_vel, base_pos, base_ang_vel).
- On X2, subscribes to Odin1 ROS2 odometry (/odin1/odometry_highfreq) in pure-odometry mode.

Examples:
    # G1 23-DOF or 29-DOF (can run with conda robojudo-plus python or system python3)
    python scripts/collect_vel_eval.py --robot g1
    python scripts/collect_vel_eval.py --robot g1_23
    python scripts/collect_vel_eval.py --robot g1_29

    # X2 with Odin1 ROS2 driver (source ROS2 Humble, run with system python3)
    /usr/bin/python3 scripts/collect_vel_eval.py --robot x2
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

import msgpack
import zmq
from vel_eval.kinematics import x2_default_extrinsics
from vel_eval.odin import Odin1Ros2Subscriber, Odin1SubscriberConfig
from vel_eval.storage import EvalRunWriter

DEFAULT_ZMQ_ENDPOINT = "tcp://127.0.0.1:5570"
DEFAULT_ODOM_TOPIC = "/odin1/odometry_highfreq"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect command + odometry telemetry for velocity evaluation.")
    parser.add_argument(
        "--robot",
        choices=("auto", "g1", "g1_23", "g1_29", "x2"),
        default="auto",
        help="Target robot type/variant. 'auto' detects from the incoming RoboJuDo telemetry stream.",
    )
    parser.add_argument(
        "--zmq-endpoint",
        default=DEFAULT_ZMQ_ENDPOINT,
        help=f"RoboJuDo ZMQ PUB telemetry endpoint (default: {DEFAULT_ZMQ_ENDPOINT}).",
    )
    parser.add_argument(
        "--odom-source",
        choices=("auto", "unitree", "odin1", "none"),
        default="auto",
        help="Odometry source. 'auto' selects unitree for G1 and odin1 for X2.",
    )
    parser.add_argument(
        "--odom-topic",
        default=DEFAULT_ODOM_TOPIC,
        help=f"ROS2 nav_msgs/Odometry topic for Odin1 on X2 (default: {DEFAULT_ODOM_TOPIC}).",
    )
    parser.add_argument(
        "--qos-reliability",
        choices=("reliable", "best_effort"),
        default="reliable",
        help="ROS2 QoS reliability for Odin1 subscription (default: reliable).",
    )
    parser.add_argument(
        "--qos-depth",
        type=int,
        default=2000,
        help="ROS2 QoS history depth for Odin1 subscription (default: 2000).",
    )
    parser.add_argument(
        "--expected-frame-id",
        default="odom",
        help="Expected header.frame_id on Odin1 Odometry messages (empty disables check).",
    )
    parser.add_argument(
        "--expected-child-frame-id",
        default="imu",
        help="Expected child_frame_id on Odin1 Odometry messages (empty disables check).",
    )
    parser.add_argument(
        "--out-dir",
        default="logs/vel_eval",
        help="Root directory for saved evaluation runs (default: logs/vel_eval).",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional suffix appended to the output folder name.",
    )
    parser.add_argument(
        "--note",
        default="",
        help="Optional free-text note saved into metadata.json.",
    )
    parser.add_argument(
        "--allow-no-odom",
        action="store_true",
        help="Continue even if ROS2 Odin1 subscriber cannot initialize (records command stream only).",
    )
    return parser.parse_args()


def _parse_robot_arg(robot_arg: str) -> tuple[str | None, str | None, int | None]:
    if robot_arg == "auto":
        return None, None, None
    if robot_arg == "g1_23":
        return "g1", "g1_23dof", 23
    if robot_arg == "g1_29":
        return "g1", "g1_29dof", 29
    return robot_arg, None, None


def _resolve_odom_source(robot: str, requested_source: str) -> str:
    if requested_source != "auto":
        return requested_source
    if robot == "x2":
        return "odin1"
    return "unitree"


def main() -> int:
    args = parse_args()

    stop_requested = False

    def _handle_signal(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    context = zmq.Context.instance()
    sub = context.socket(zmq.SUB)
    sub.setsockopt(zmq.LINGER, 0)
    sub.setsockopt(zmq.RCVHWM, 2000)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.connect(args.zmq_endpoint)

    poller = zmq.Poller()
    poller.register(sub, zmq.POLLIN)

    writer: EvalRunWriter | None = None
    odin_sub: Odin1Ros2Subscriber | None = None
    detected_robot, requested_variant, requested_dofs = _parse_robot_arg(args.robot)
    detected_variant: str | None = requested_variant
    odom_source: str | None = None if detected_robot is None else _resolve_odom_source(detected_robot, args.odom_source)
    latest_odom: dict | None = None
    last_telemetry: dict | None = None
    odom_rx_total = 0
    last_odom_rx_total = 0

    def _on_odin_sample(sample: dict) -> None:
        nonlocal latest_odom, odom_rx_total
        latest_odom = sample
        odom_rx_total += 1
        if writer is not None:
            writer.write_odom(sample)

    def _ensure_writer(
        robot_name: str,
        robot_variant: str,
        env_num_dofs: int | None,
        config_name: str,
        policy_freq: float,
    ) -> EvalRunWriter:
        nonlocal writer
        if writer is None:
            resolved_source = _resolve_odom_source(robot_name, args.odom_source)
            metadata = {
                "robot": robot_name,
                "robot_variant": robot_variant,
                "env_num_dofs": env_num_dofs,
                "config_name": config_name,
                "policy_freq": policy_freq,
                "odom_source": resolved_source,
                "odom_topic": args.odom_topic if resolved_source == "odin1" else "rt/odommodestate",
                "zmq_endpoint": args.zmq_endpoint,
                "note": args.note,
                "extrinsics": x2_default_extrinsics() if robot_name == "x2" else {},
            }
            writer = EvalRunWriter(args.out_dir, metadata=metadata, run_name=args.run_name)
            print(f"\n[collect_vel_eval] Recording to {writer.run_dir}")
        return writer

    def _ensure_odin() -> None:
        nonlocal odin_sub
        if odin_sub is not None or odom_source != "odin1":
            return
        cfg = Odin1SubscriberConfig(
            topic=args.odom_topic,
            expected_frame_id=args.expected_frame_id,
            expected_child_frame_id=args.expected_child_frame_id,
            qos_depth=args.qos_depth,
            qos_reliability=args.qos_reliability,
            background_spin=True,
        )
        try:
            odin_sub = Odin1Ros2Subscriber(cfg, _on_odin_sample)
            print(f"[collect_vel_eval] Subscribed to Odin1 ROS2 topic: {args.odom_topic} (background spin)")
        except RuntimeError as exc:
            if not args.allow_no_odom:
                raise
            print(f"\n[WARN] {exc}\n[WARN] Continuing with --allow-no-odom (command-only).")

    if odom_source == "odin1":
        _ensure_odin()

    print(f"[collect_vel_eval] Listening for RoboJuDo telemetry on {args.zmq_endpoint} (Ctrl+C to stop)...")

    last_status_at = time.monotonic()
    start_wall = last_status_at

    try:
        while not stop_requested:
            events = dict(poller.poll(timeout=10))
            if sub in events:
                drained = 0
                while drained < 200:
                    try:
                        raw = sub.recv(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    drained += 1
                    sample = msgpack.unpackb(raw, raw=False)
                    if not isinstance(sample, dict):
                        continue
                    robot_name = str(sample.get("robot") or detected_robot or "unknown").lower()
                    sample_dofs = sample.get("env_num_dofs") or requested_dofs
                    sample_variant = str(
                        sample.get("robot_variant")
                        or requested_variant
                        or (f"{robot_name}_{sample_dofs}dof" if sample_dofs else robot_name)
                    )
                    detected_variant = sample_variant
                    if detected_robot is None:
                        detected_robot = robot_name
                        odom_source = _resolve_odom_source(detected_robot, args.odom_source)
                        if odom_source == "odin1":
                            _ensure_odin()
                    active_writer = _ensure_writer(
                        robot_name,
                        sample_variant,
                        int(sample_dofs) if sample_dofs is not None else None,
                        str(sample.get("config_name") or ""),
                        float(sample.get("policy_freq") or 50.0),
                    )
                    active_writer.write_telemetry(sample)
                    last_telemetry = sample

            now = time.monotonic()
            dt_status = now - last_status_at
            if dt_status >= 0.5:
                last_status_at = now
                elapsed = now - start_wall
                tel_n = writer.telemetry_count if writer is not None else 0
                odom_n = writer.odom_count if writer is not None else 0
                dropped = writer.dropped_count if writer is not None else 0
                odom_hz = (odom_rx_total - last_odom_rx_total) / max(dt_status, 1e-6)
                last_odom_rx_total = odom_rx_total

                mode_str = last_telemetry.get("mode", "WAITING") if last_telemetry else "WAITING"
                cmd = (last_telemetry or {}).get("locomotion_command")
                cmd_str = f"({cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f})" if cmd and len(cmd) >= 3 else "(idle)"
                if odom_source == "odin1":
                    odom_status = (
                        f"odin1={odom_n} ({odom_hz:.0f}Hz valid={latest_odom['valid']})"
                        if latest_odom is not None
                        else "odin1=waiting"
                    )
                elif last_telemetry and last_telemetry.get("base_lin_vel") is not None:
                    bv = last_telemetry["base_lin_vel"]
                    odom_status = f"vel=({bv[0]:+.2f},{bv[1]:+.2f})"
                else:
                    odom_status = "odom=n/a"
                drop_str = f" drop={dropped}" if dropped else ""
                sys.stdout.write(
                    f"\r[{elapsed:6.1f}s] robot={detected_variant or detected_robot or '?'} mode={mode_str} "
                    f"tel={tel_n} cmd={cmd_str} {odom_status}{drop_str}   "
                )
                sys.stdout.flush()
    finally:
        print("\n[collect_vel_eval] Stopping and flushing files...")
        if odin_sub is not None:
            odin_sub.close()
        sub.close(linger=0)
        if writer is not None:
            writer.close()
            print(
                f"[collect_vel_eval] Saved run to {Path(writer.run_dir).resolve()} "
                f"(telemetry={writer.telemetry_count}, odom={writer.odom_count}, dropped={writer.dropped_count})"
            )
        else:
            print("[collect_vel_eval] No telemetry packets received; nothing saved.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
