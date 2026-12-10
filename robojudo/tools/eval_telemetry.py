import logging
import time

import msgpack
import numpy as np
import zmq
from pydantic import Field

from robojudo.config import Config

logger = logging.getLogger(__name__)

DEFAULT_EVAL_TELEMETRY_ENDPOINT = "tcp://127.0.0.1:5570"
WAIST_JOINT_NAMES = ("waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint")


class EvalTelemetryCfg(Config):
    """Configuration for the non-blocking ZMQ telemetry publisher."""

    enabled: bool = True
    endpoint: str = DEFAULT_EVAL_TELEMETRY_ENDPOINT
    send_hwm: int = Field(default=100, gt=0)


def _to_float_list(values) -> list[float] | None:
    if values is None:
        return None
    return np.asarray(values, dtype=np.float32).reshape(-1).tolist()


class EvalTelemetryPublisher:
    """Non-blocking ZMQ PUB stream for out-of-process velocity evaluation."""

    def __init__(self, cfg: EvalTelemetryCfg, robot: str = "", config_name: str = "", policy_freq: float = 50.0):
        self.cfg = cfg
        self.robot = robot
        self.config_name = config_name
        self.policy_freq = float(policy_freq)
        self.enabled = bool(cfg.enabled)
        self._socket = None
        self._waist_joint_names: list[str] = []
        self._waist_indices: np.ndarray | None = None
        self.env_num_dofs: int | None = None
        self.robot_variant: str = robot
        self._publish_error_logged = False

        if not self.enabled:
            return

        context = zmq.Context.instance()
        socket = context.socket(zmq.PUB)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.SNDHWM, cfg.send_hwm)
        try:
            socket.bind(cfg.endpoint)
        except zmq.ZMQError as exc:
            socket.close(linger=0)
            self.enabled = False
            logger.warning("Disabled eval telemetry publisher on %s: %s", cfg.endpoint, exc)
            return

        self._socket = socket
        logger.info("Eval telemetry publisher bound on %s", cfg.endpoint)

    def configure_joints(self, joint_names: list[str]) -> None:
        """Cache waist joint indices and DOF count for G1 23/29-DOF and X2 telemetry."""
        self.env_num_dofs = len(joint_names)
        if self.robot:
            self.robot_variant = f"{self.robot}_{self.env_num_dofs}dof"
        names = []
        indices = []
        for joint_name in WAIST_JOINT_NAMES:
            if joint_name in joint_names:
                names.append(joint_name)
                indices.append(joint_names.index(joint_name))
        self._waist_joint_names = names
        self._waist_indices = np.asarray(indices, dtype=np.int32) if indices else None

    def publish(
        self,
        *,
        env_data,
        extras: dict | None,
        timestep: int,
        mode: str,
        rl_active: bool,
    ) -> bool:
        """Publish one control-tick telemetry snapshot without blocking."""
        if not self.enabled or self._socket is None:
            return False

        try:
            loco_cmd = None
            if extras:
                raw_cmd = extras.get("locomotion_command")
                if raw_cmd is not None:
                    loco_cmd = _to_float_list(raw_cmd)

            waist_pos = None
            waist_vel = None
            if self._waist_indices is not None and env_data is not None:
                dof_pos = getattr(env_data, "dof_pos", None)
                dof_vel = getattr(env_data, "dof_vel", None)
                if dof_pos is not None:
                    waist_pos = np.asarray(dof_pos, dtype=np.float32)[self._waist_indices].tolist()
                if dof_vel is not None:
                    waist_vel = np.asarray(dof_vel, dtype=np.float32)[self._waist_indices].tolist()

            payload = {
                "kind": "telemetry",
                "schema_version": 1,
                "mono_ns": time.monotonic_ns(),
                "wall_time": time.time(),
                "timestep": int(timestep),
                "robot": self.robot,
                "robot_variant": self.robot_variant,
                "env_num_dofs": self.env_num_dofs,
                "config_name": self.config_name,
                "policy_freq": self.policy_freq,
                "mode": str(mode),
                "rl_active": bool(rl_active),
                "locomotion_command": loco_cmd,
                "base_pos": _to_float_list(getattr(env_data, "base_pos", None)) if env_data is not None else None,
                "base_quat": _to_float_list(getattr(env_data, "base_quat", None)) if env_data is not None else None,
                "base_lin_vel": _to_float_list(getattr(env_data, "base_lin_vel", None))
                if env_data is not None
                else None,
                "base_ang_vel": _to_float_list(getattr(env_data, "base_ang_vel", None))
                if env_data is not None
                else None,
                "waist_joint_names": self._waist_joint_names,
                "waist_dof_pos": waist_pos,
                "waist_dof_vel": waist_vel,
            }

            self._socket.send(msgpack.packb(payload, use_bin_type=True), flags=zmq.NOBLOCK)
            return True
        except zmq.Again:
            return False
        except Exception as exc:
            if not self._publish_error_logged:
                logger.warning("Failed to publish eval telemetry on %s: %s", self.cfg.endpoint, exc)
                self._publish_error_logged = True
            return False

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close(linger=0)
            self._socket = None
        self.enabled = False
