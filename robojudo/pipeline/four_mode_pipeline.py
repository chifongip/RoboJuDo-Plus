import logging
import time
from enum import Enum

import numpy as np

from robojudo.pipeline.upper_body_zmq_pipeline import UpperBodyZmqPipelineMixin
from robojudo.utils.util_func import get_gravity_orientation

logger = logging.getLogger(__name__)


class ControlMode(str, Enum):
    PASSIVE_DEFAULT = "PASSIVE_DEFAULT"
    DAMPING_DEFAULT = "DAMPING_DEFAULT"
    JOINT_DEFAULT = "JOINT_DEFAULT"
    RL_DEFAULT = "RL_DEFAULT"
    RECOVERY_DEFAULT = "RECOVERY_DEFAULT"


MODE_COMMANDS = {f"[{mode.value}]": mode for mode in ControlMode if mode != ControlMode.RECOVERY_DEFAULT}
FALL_TILT_THRESHOLD_RAD = 1.0
ELASTIC_BAND_COMMANDS = {
    "[ELASTIC_BAND_LOWER]": "lower_elastic_band",
    "[ELASTIC_BAND_LIFT]": "lift_elastic_band",
    "[ELASTIC_BAND_TOGGLE]": "toggle_elastic_band",
}


class FourModePipelineMixin(UpperBodyZmqPipelineMixin):
    """Four deployment modes shared by robot-specific RL pipelines."""

    @property
    def _mode_label(self) -> str:
        return getattr(self, "_mode_robot_name", "ROBOT")

    @staticmethod
    def _initial_policy_cfg(cfg):
        return cfg.policy

    def __init__(self, cfg):
        self._mode_robot_name = cfg.robot.upper()
        self.mode = ControlMode.PASSIVE_DEFAULT
        self._joint_default_start = None
        self._joint_default_step = 0
        self._joint_default_complete = False
        self._shutdown_requested = False
        self._manual_mode_override: ControlMode | None = ControlMode.PASSIVE_DEFAULT
        self.should_exit = False
        self._joint_default_dof = cfg.joint_default_dof
        self._joint_default_target = np.asarray(self._joint_default_dof.default_pos, dtype=np.float32)
        self._joint_default_stiffness = np.asarray(self._joint_default_dof.stiffness, dtype=np.float32)
        self._joint_default_damping = np.asarray(self._joint_default_dof.damping, dtype=np.float32)
        self._joint_default_steps = max(1, round(cfg.joint_default_duration * self._initial_policy_cfg(cfg).freq))
        self._default_damping = float(cfg.default_damping)
        super().__init__(cfg=cfg)

        if self._joint_default_dof.joint_names != self.env.joint_names:
            raise ValueError(f"{self._mode_label} JOINT_DEFAULT joint order must match the environment joint order")
        self._rl_stiffness = self.stiffness_from_env()
        self._rl_damping = self.damping_from_env()
        self._enter_mode(ControlMode.PASSIVE_DEFAULT, force=True)

    def _upper_body_enable_available(self) -> bool:
        if self.mode != ControlMode.RL_DEFAULT:
            logger.warning("Ignored upper-body enable outside RL_DEFAULT")
            return False
        if not self._upper_body_control_available():
            logger.warning("Ignored upper-body enable while the active policy controls the arms")
            return False
        return True

    @property
    def _has_default_pose_mode(self) -> bool:
        # Startup and policy activation are owned by this mode state machine.
        return False

    def stiffness_from_env(self):
        return np.asarray(self.env.dof_cfg.stiffness, dtype=np.float32).copy()

    def damping_from_env(self):
        return np.asarray(self.env.dof_cfg.damping, dtype=np.float32).copy()

    def prepare(self, init_motor_angle=None, prepare_seconds=None):
        del init_motor_angle, prepare_seconds
        self._manual_mode_override = ControlMode.PASSIVE_DEFAULT
        self._enter_mode(ControlMode.PASSIVE_DEFAULT, force=True)
        self.env.command_passive()
        logger.warning(
            "%s ready in PASSIVE_DEFAULT; select JOINT_DEFAULT before RL_DEFAULT",
            self._mode_label,
        )

    def _enter_mode(self, requested: ControlMode, force: bool = False) -> bool:
        if requested == self.mode and not force:
            return True
        if (
            requested == ControlMode.RL_DEFAULT
            and not force
            and not (self.mode == ControlMode.JOINT_DEFAULT and self._joint_default_complete)
        ):
            logger.error("Rejected RL_DEFAULT: JOINT_DEFAULT interpolation has not completed")
            return False

        reset_observer = getattr(self.env, "reset_observer", None)
        if reset_observer is not None:
            reset_observer()
            set_eligible = getattr(self.env, "set_observer_eligible", None)
            set_eligible(False)
        previous = self.mode
        policy_modes = (ControlMode.RL_DEFAULT, ControlMode.RECOVERY_DEFAULT)
        if previous in policy_modes and requested not in policy_modes:
            self._on_leave_rl()
        self.mode = requested
        if requested in (ControlMode.PASSIVE_DEFAULT, ControlMode.DAMPING_DEFAULT):
            self._set_upper_body_enabled(False)
            self._joint_default_complete = False
            self._joint_default_start = None
        elif requested == ControlMode.JOINT_DEFAULT:
            self._set_upper_body_enabled(False)
            self._joint_default_start = self.env.dof_pos.astype(np.float32)
            self._joint_default_step = 0
            self._joint_default_complete = False
            self.env.set_control_joint_names(self.env.joint_names)
            self.env.set_gains(self._joint_default_stiffness, self._joint_default_damping)
            self.env.arm_position_control()
        elif requested == ControlMode.RL_DEFAULT:
            self.env.set_control_joint_names(self.env.joint_names)
            self.env.set_gains(self._rl_stiffness, self._rl_damping)
            self.env.arm_position_control()
            self._on_enter_rl()
            if getattr(self, "_upper_body_indices", np.asarray([])).size:
                self._upper_body_filtered = self.env.dof_pos[self._upper_body_indices].astype(np.float32)
                self._upper_body_stream_was_fresh = False
        elif requested == ControlMode.RECOVERY_DEFAULT:
            self._set_upper_body_enabled(False)
            self.env.arm_position_control()

        logger.warning(
            "%s mode: %s -> %s",
            self._mode_label,
            previous.value,
            requested.value,
        )
        self._reset_upper_body_feedback()
        return True

    def _on_enter_rl(self):
        self.policy.reset()
        inner = self._inner_policy()
        if hasattr(inner, "set_default_pose_mode"):
            inner.set_default_pose_mode(False)

    def _on_leave_rl(self):
        self._set_upper_body_enabled(False)
        if hasattr(self.policy, "close_progress"):
            self.policy.close_progress()

    def _reset_policy_state(self):
        self.policy.reset()

    def _force_damping(self, reason: str):
        logger.error("Forcing DAMPING_DEFAULT: %s", reason)
        self._manual_mode_override = None
        self._enter_mode(ControlMode.DAMPING_DEFAULT, force=True)
        self.env.command_damping(self._default_damping)

    def _process_commands(self, commands: list[str]):
        if "[SHUTDOWN]" in commands:
            self._force_damping("shutdown requested")
            self.env.shutdown()
            self._shutdown_requested = True
            self.should_exit = True
            return
        if "[SIM_REBORN]" in commands and hasattr(self.env, "reborn"):
            self._set_upper_body_enabled(False)
            self._manual_mode_override = ControlMode.PASSIVE_DEFAULT
            self.env.reborn()
            self._reset_policy_state()
            inner = self._inner_policy()
            if hasattr(inner, "reset_posture_commands"):
                inner.reset_posture_commands()
            self._enter_mode(ControlMode.PASSIVE_DEFAULT, force=True)
            return

        for command in commands:
            if command == "[RECORD_START_STOP]":
                self._toggle_recording_episode()
                continue
            if command == "[RECORD_PAUSE_RESUME]":
                self._toggle_recording_pause()
                continue
            if command == "[RECORD_CONFIRM_SAVE]":
                self._confirm_recording_save()
                continue
            if command == "[RECORD_DISCARD]":
                self._discard_recording()
                continue
            if command == "[UPPER_BODY_TOGGLE]":
                self._toggle_upper_body()
                continue
            requested = MODE_COMMANDS.get(command)
            if requested is not None:
                if self._enter_mode(requested):
                    self._manual_mode_override = (
                        requested if requested in (ControlMode.PASSIVE_DEFAULT, ControlMode.JOINT_DEFAULT) else None
                    )
                continue
            method_name = ELASTIC_BAND_COMMANDS.get(command)
            if method_name is not None:
                method = getattr(self.env, method_name, None)
                if method is None:
                    logger.warning("Ignored %s: environment has no ElasticBand", command)
                else:
                    method()

    def _safety_check_before_command(self):
        if not self.do_safety_check:
            return
        if self.mode == ControlMode.RECOVERY_DEFAULT:
            return
        if self.mode == getattr(self, "_manual_mode_override", None):
            return
        try:
            tilt = self._robot_tilt()
        except FloatingPointError as exc:
            self._force_damping(str(exc))
            return
        if tilt > FALL_TILT_THRESHOLD_RAD and self.mode != ControlMode.DAMPING_DEFAULT:
            self._force_damping(f"robot tilt {tilt:.3f} rad exceeds {FALL_TILT_THRESHOLD_RAD:.1f} rad")

    def _robot_tilt(self) -> float:
        base_quat = np.asarray(self.env.base_quat)
        if not np.all(np.isfinite(base_quat)):
            raise FloatingPointError("robot orientation contains non-finite values")
        gravity = get_gravity_orientation(base_quat)
        tilt = float(np.arccos(np.clip(-gravity[2], -1.0, 1.0)))
        if not np.isfinite(tilt):
            raise FloatingPointError("robot tilt is non-finite")
        return tilt

    def _step_joint_default(self):
        if self._joint_default_start is None:
            self._joint_default_start = self.env.dof_pos.astype(np.float32)
        self._joint_default_step = min(self._joint_default_step + 1, self._joint_default_steps)
        alpha = self._joint_default_step / self._joint_default_steps
        target = (1.0 - alpha) * self._joint_default_start + alpha * self._joint_default_target
        self.env.step(target)
        self._upper_body_command_submitted = True
        if self._joint_default_step == self._joint_default_steps and not self._joint_default_complete:
            self._joint_default_complete = True
            logger.warning("JOINT_DEFAULT interpolation complete; RL_DEFAULT is now enabled")
        return target

    def _supports_observer_policy(self, policy) -> bool:
        """Allow a robot pipeline to opt in the policy families it supports."""
        return False

    def _sync_observer_eligibility(self):
        env = getattr(self, "env", None)
        if getattr(env, "observer_enabled", False):
            inner = self._inner_policy()
            eligible = self.mode == ControlMode.RL_DEFAULT and self._supports_observer_policy(inner)
            manager = getattr(self, "policy_manager", None)
            if manager is not None:
                eligible = eligible and (
                    manager.current_policy_id == manager.policy_loco_id
                    and manager.interp_state == manager.InterpState.IDLE
                )
            identity = id(inner)
            if identity != getattr(self, "_observer_policy_identity", None):
                env.reset_observer()
                self._observer_policy_identity = identity
            env.set_observer_eligible(eligible)

    def _send_policy_target(self, pd_target, hand_pose=None):
        self._sync_observer_eligibility()
        self._send_upper_body_target(pd_target, hand_pose)

    def _step_rl_policy(self, env_data, ctrl_data, dry_run: bool):
        started = time.perf_counter()
        obs, extras = self.policy.get_observation(env_data, ctrl_data)
        pd_target = self.policy.get_pd_target(obs)
        self._upper_body_timing_ms = {"policy": 1000 * (time.perf_counter() - started)}
        self._refresh_upper_body_feedback(ctrl_data)
        pd_target = self._apply_pd_target_override(pd_target, ctrl_data)
        if not dry_run:
            started = time.perf_counter()
            self._send_policy_target(pd_target, extras.get("hand_pose"))
            self._upper_body_timing_ms["env_step"] = 1000 * (time.perf_counter() - started)
        return pd_target, extras

    def _post_mode_step(self, env_data, ctrl_data, extras, pd_target, rl_active: bool):
        self._update_upper_body_feedback(env_data, ctrl_data, pd_target)
        commands = ctrl_data.get("COMMANDS", [])
        self.timestep += 1
        self.ctrl_manager.post_step_callback(ctrl_data)
        self.policy.post_step_callback(commands)
        self._record_upper_body_sample(env_data, extras, pd_target, rl_active=rl_active)
        publish_eval = getattr(self, "_publish_eval_telemetry", None)
        if publish_eval is not None:
            mode_obj = getattr(self, "mode", None)
            publish_eval(
                env_data,
                extras,
                mode=mode_obj.value if mode_obj is not None else "UNKNOWN",
                rl_active=rl_active,
            )
        if self.visualizer is not None and rl_active:
            self.policy.debug_viz(self.visualizer, env_data, ctrl_data, extras)
        if self.cfg.debug.log_obs:
            self._log_control_step(env_data, ctrl_data, extras, pd_target)

    def _log_control_step(self, env_data, ctrl_data, extras, pd_target):
        extras = dict(extras)
        if self._debug_observer_status is not None:
            extras["observer"] = self._debug_observer_status
        extras["control_step_ms"] = 1000 * (time.perf_counter() - self._control_step_started)
        self.debug_logger.log(
            env_data=env_data, ctrl_data=ctrl_data, extras=extras, pd_target=pd_target, timestep=self.timestep
        )

    def step(self, dry_run=False):
        log_observations = getattr(self, "debug_logger", None) is not None
        if log_observations:
            self._control_step_started = time.perf_counter()
        self._upper_body_command_submitted = False
        self._upper_body_timing_ms = {}
        try:
            self.env.update()
        except RuntimeError as exc:
            if dry_run:
                raise
            self._force_damping(str(exc))
            return

        env_data = self.env.get_data()
        ctrl_data = self.ctrl_manager.get_ctrl_data(env_data)

        extras = {}
        pd_target = self.env.dof_pos
        try:
            self._process_commands(ctrl_data.get("COMMANDS", []))
            self._safety_check_before_command()
            if not self._shutdown_requested:
                if dry_run:
                    pd_target, extras = self._step_rl_policy(env_data, ctrl_data, dry_run=True)
                elif self.mode == ControlMode.PASSIVE_DEFAULT:
                    self.env.command_passive()
                elif self.mode == ControlMode.DAMPING_DEFAULT:
                    self.env.command_damping(self._default_damping)
                elif self.mode == ControlMode.JOINT_DEFAULT:
                    pd_target = self._step_joint_default()
                elif self.mode in (ControlMode.RL_DEFAULT, ControlMode.RECOVERY_DEFAULT):
                    pd_target, extras = self._step_rl_policy(env_data, ctrl_data, dry_run=False)
        except (FloatingPointError, RuntimeError, TypeError, ValueError) as exc:
            if dry_run:
                raise
            self._force_damping(str(exc))

        if log_observations:
            observer_status = getattr(self.env, "get_observer_status", None)
            self._debug_observer_status = observer_status() if observer_status is not None else None
        self._eval_dry_run = bool(dry_run)
        try:
            self._post_mode_step(
                env_data,
                ctrl_data,
                extras,
                pd_target,
                rl_active=self.mode in (ControlMode.RL_DEFAULT, ControlMode.RECOVERY_DEFAULT),
            )
        finally:
            self._eval_dry_run = False
