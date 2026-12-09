"""Reserved ROS2 Odometry subscriber interface for Odin1 on X2."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass
class Odin1SubscriberConfig:
    """Configuration for subscribing to Odin1 pure-odometry ROS2 topics."""

    topic: str = "/odin1/odometry_highfreq"
    expected_frame_id: str = "odom"
    expected_child_frame_id: str = "imu"
    node_name: str = "robojudo_odin1_eval_monitor"
    qos_depth: int = 2000
    qos_reliability: str = "reliable"
    background_spin: bool = True


def parse_odometry_message(msg: Any, rx_mono_ns: int | None = None) -> dict[str, Any]:
    """Convert a nav_msgs/msg/Odometry message into a plain serializable dict."""
    if rx_mono_ns is None:
        rx_mono_ns = time.monotonic_ns()

    pos = msg.pose.pose.position
    quat = msg.pose.pose.orientation
    lin = msg.twist.twist.linear
    ang = msg.twist.twist.angular

    position = [float(pos.x), float(pos.y), float(pos.z)]
    quaternion = [float(quat.x), float(quat.y), float(quat.z), float(quat.w)]
    linear_velocity = [float(lin.x), float(lin.y), float(lin.z)]
    angular_velocity = [float(ang.x), float(ang.y), float(ang.z)]

    q_norm = math.sqrt(sum(v * v for v in quaternion))
    all_finite = all(math.isfinite(v) for v in (*position, *quaternion, *linear_velocity, *angular_velocity))
    valid = all_finite and math.isfinite(q_norm) and q_norm > 1e-6
    if valid:
        quaternion = [v / q_norm for v in quaternion]

    cov = list(msg.pose.covariance) if hasattr(msg.pose, "covariance") else []
    pose_cov0 = float(cov[0]) if len(cov) > 0 and math.isfinite(float(cov[0])) else None

    stamp = msg.header.stamp
    header_stamp_sec = float(stamp.sec) + float(stamp.nanosec) * 1e-9

    return {
        "mono_ns": int(rx_mono_ns),
        "wall_time": time.time(),
        "header_stamp_sec": header_stamp_sec,
        "frame_id": str(msg.header.frame_id),
        "child_frame_id": str(msg.child_frame_id),
        "position": position,
        "quaternion": quaternion,
        "linear_velocity": linear_velocity,
        "angular_velocity": angular_velocity,
        "pose_cov0": pose_cov0,
        "valid": bool(valid),
    }


class Odin1Ros2Subscriber:
    """Standalone ROS2 subscriber for Odin1 /odin1/odometry_highfreq (lazy rclpy import)."""

    def __init__(self, cfg: Odin1SubscriberConfig, callback: Callable[[dict[str, Any]], None]):
        try:
            import rclpy
            from nav_msgs.msg import Odometry
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.node import Node
            from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        except ImportError as exc:
            raise RuntimeError(
                "X2 Odin1 mode requires ROS2 Python packages (rclpy, nav_msgs). "
                "Source ROS2 Humble and run with `/usr/bin/python3 scripts/collect_vel_eval.py --robot x2`."
            ) from exc

        self._rclpy = rclpy
        self._cfg = cfg
        self._callback = callback
        self._owns_rclpy = not rclpy.ok()
        if self._owns_rclpy:
            rclpy.init(args=None)

        self._node = Node(cfg.node_name)
        reliability = (
            ReliabilityPolicy.BEST_EFFORT
            if cfg.qos_reliability.lower() == "best_effort"
            else ReliabilityPolicy.RELIABLE
        )
        # Match odin_ros_driver's RELIABLE + VOLATILE high-rate queue to avoid drops at 400 Hz.
        qos = QoSProfile(
            depth=max(1, int(cfg.qos_depth)),
            reliability=reliability,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._sub = self._node.create_subscription(Odometry, cfg.topic, self._on_odom, qos)
        self._frame_warned = False

        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._stop_event = threading.Event()
        self._spin_thread: threading.Thread | None = None
        if cfg.background_spin:
            self._spin_thread = threading.Thread(target=self._spin_loop, daemon=True)
            self._spin_thread.start()

    def _on_odom(self, msg: Any) -> None:
        sample = parse_odometry_message(msg)
        if not self._frame_warned:
            if (self._cfg.expected_frame_id and sample["frame_id"] != self._cfg.expected_frame_id) or (
                self._cfg.expected_child_frame_id and sample["child_frame_id"] != self._cfg.expected_child_frame_id
            ):
                print(
                    f"[WARN] Odin1 frame mismatch: got '{sample['frame_id']}' -> '{sample['child_frame_id']}', "
                    f"expected '{self._cfg.expected_frame_id}' -> '{self._cfg.expected_child_frame_id}'"
                )
            self._frame_warned = True
        self._callback(sample)

    def _spin_loop(self) -> None:
        while not self._stop_event.is_set() and self._rclpy.ok():
            self._executor.spin_once(timeout_sec=0.02)

    def spin_once(self, timeout_sec: float = 0.01) -> None:
        if self._spin_thread is not None:
            return
        if self._rclpy.ok():
            self._executor.spin_once(timeout_sec=timeout_sec)

    def close(self) -> None:
        self._stop_event.set()
        if self._spin_thread is not None and self._spin_thread.is_alive():
            self._spin_thread.join(timeout=2.0)
        try:
            self._executor.remove_node(self._node)
            self._executor.shutdown()
            self._node.destroy_node()
        finally:
            if self._owns_rclpy and self._rclpy.ok():
                self._rclpy.shutdown()
