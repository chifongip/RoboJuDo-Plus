import logging
from abc import ABC, abstractmethod

from robojudo.tools.debug_log import DebugLogger
from robojudo.tools.eval_telemetry import EvalTelemetryPublisher

from .pipeline_cfgs import PipelineCfg

logger = logging.getLogger(__name__)


class Pipeline(ABC):
    """
    Base Controller Module
    """

    def __init__(self, cfg: PipelineCfg):
        self.cfg = cfg

        if cfg.device == "auto":
            import torch

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = cfg.device
        logger.info(f"Using device: {self.device}")

        if self.cfg.debug.log_obs:
            self.debug_logger = DebugLogger(run_cfg=cfg)

        self.eval_telemetry = EvalTelemetryPublisher(
            cfg.eval_telemetry,
            robot=str(getattr(cfg, "robot", "")),
            config_name=cfg.__class__.__name__,
        )
        self._eval_telemetry_joints_configured = False

        self.dt = 1.0 / 50  # default
        self.timestep = 0
        self.do_safety_check = self.cfg.do_safety_check

    def _publish_eval_telemetry(self, env_data, extras, *, mode: str, rl_active: bool, dry_run: bool = False):
        if dry_run or getattr(self, "_eval_dry_run", False):
            return
        publisher = getattr(self, "eval_telemetry", None)
        if publisher is None or not publisher.enabled:
            return
        if not getattr(self, "_eval_telemetry_joints_configured", False):
            env = getattr(self, "env", None)
            if env is not None and hasattr(env, "joint_names"):
                publisher.configure_joints(list(env.joint_names))
            publisher.policy_freq = float(getattr(self, "freq", 50.0))
            self._eval_telemetry_joints_configured = True
        publisher.publish(
            env_data=env_data,
            extras=extras,
            timestep=getattr(self, "timestep", 0),
            mode=mode,
            rl_active=rl_active,
        )

    def close_eval_telemetry(self):
        publisher = getattr(self, "eval_telemetry", None)
        if publisher is not None:
            publisher.close()

    @abstractmethod
    def step(self):
        raise NotImplementedError

    @abstractmethod
    def prepare(self):
        raise NotImplementedError

    def safety_check(self):
        return
