import importlib
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import msgpack
import numpy as np
import zmq

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def _dash_available() -> bool:
    return importlib.util.find_spec("dash") is not None and importlib.util.find_spec("plotly") is not None


class TestVelEvalKinematicsAndStorage(unittest.TestCase):
    def test_x2_odin_lever_arm_cancellation_during_waist_motion(self):
        from vel_eval.kinematics import (
            X2_TORSO_TO_ODIN_IMU_RPY,
            X2_TORSO_TO_ODIN_IMU_XYZ,
            invert_transform,
            make_transform,
            matrix_to_quat_xyzw,
            quat_xyzw_to_matrix,
            reconstruct_x2_pelvis_trajectory,
            rpy_to_matrix,
            x2_pelvis_to_torso_matrix,
        )

        # Simulate pelvis moving at constant +0.6 m/s in body X while waist yaw oscillates.
        dt = 0.02
        n = 100
        t = np.arange(n, dtype=np.float64) * dt
        vx_true = 0.6
        vy_true = -0.15
        vyaw_true = 0.25

        tf_torso_sensor = make_transform(X2_TORSO_TO_ODIN_IMU_XYZ, rpy_to_matrix(X2_TORSO_TO_ODIN_IMU_RPY))
        pelvis_pos_true = np.zeros((n, 3), dtype=np.float64)
        pelvis_quat_true = np.zeros((n, 4), dtype=np.float64)
        waist_pos = np.zeros((n, 3), dtype=np.float64)
        sensor_pos = np.zeros((n, 3), dtype=np.float64)
        sensor_quat = np.zeros((n, 4), dtype=np.float64)

        pos = np.array([0.0, 0.0, 0.72], dtype=np.float64)
        yaw = 0.0
        for i in range(n):
            if i > 0:
                yaw += vyaw_true * dt
                r_wb = rpy_to_matrix((0.0, 0.0, yaw))
                pos = pos + r_wb @ np.array([vx_true * dt, vy_true * dt, 0.0])
            pelvis_pos_true[i] = pos
            r_pelvis = rpy_to_matrix((0.0, 0.0, yaw))
            pelvis_quat_true[i] = matrix_to_quat_xyzw(r_pelvis)

            # Active waist yaw & pitch motion that would corrupt raw sensor velocity
            wy = 0.4 * np.sin(2.0 * np.pi * 0.5 * t[i])
            wp = 0.1 * np.cos(2.0 * np.pi * 0.5 * t[i])
            wr = 0.0
            waist_pos[i] = [wy, wp, wr]

        # Generate Odin1 samples at shifted timestamps odom_t = t + 0.005s to exercise interpolation + SLERP
        odom_t = t + 0.005
        pos_o = np.array([0.0, 0.0, 0.72], dtype=np.float64)
        yaw_o = 0.0
        for i in range(n):
            dt_step = odom_t[i] if i == 0 else dt
            yaw_o += vyaw_true * dt_step
            r_wb_o = rpy_to_matrix((0.0, 0.0, yaw_o))
            pos_o = pos_o + r_wb_o @ np.array([vx_true * dt_step, vy_true * dt_step, 0.0])
            wy_o = 0.4 * np.sin(2.0 * np.pi * 0.5 * odom_t[i])
            wp_o = 0.1 * np.cos(2.0 * np.pi * 0.5 * odom_t[i])
            tf_world_pelvis = make_transform(pos_o, r_wb_o)
            tf_world_sensor = tf_world_pelvis @ x2_pelvis_to_torso_matrix(wy_o, wp_o, 0.0) @ tf_torso_sensor
            sensor_pos[i] = tf_world_sensor[:3, 3]
            sensor_quat[i] = matrix_to_quat_xyzw(tf_world_sensor[:3, :3])
            self.assertTrue(np.allclose(quat_xyzw_to_matrix(sensor_quat[i]), tf_world_sensor[:3, :3], atol=1e-6))
            self.assertTrue(np.allclose(tf_world_sensor @ invert_transform(tf_world_sensor), np.eye(4), atol=1e-9))

        recon = reconstruct_x2_pelvis_trajectory(
            t_tel_sec=t,
            waist_dof_pos=waist_pos,
            odom_t_sec=odom_t,
            odom_pos=sensor_pos,
            odom_quat=sensor_quat,
            odom_valid_raw=np.ones(n, dtype=bool),
            smooth_window_s=0.0,
        )

        # Interior samples should accurately recover pelvis pose and body velocity
        interior = slice(3, n - 3)
        self.assertTrue(np.all(recon["valid"][interior]))
        np.testing.assert_allclose(recon["pelvis_pos"][interior], pelvis_pos_true[interior], atol=2e-3)
        np.testing.assert_allclose(recon["lin_vel_body"][interior, 0], vx_true, atol=0.02)
        np.testing.assert_allclose(recon["lin_vel_body"][interior, 1], vy_true, atol=0.02)
        np.testing.assert_allclose(recon["ang_vel_body"][interior, 2], vyaw_true, atol=0.02)

    def test_storage_roundtrip_x2_and_g1_and_placeholder_analysis(self):
        from vel_eval.analysis import analyze_segments, suggest_steady_segments
        from vel_eval.storage import EvalRunWriter, list_runs, load_run, load_segments, save_segments

        with tempfile.TemporaryDirectory() as tmp:
            # 1. X2 dual-stream run
            writer = EvalRunWriter(
                tmp,
                metadata={"robot": "x2", "config_name": "x2_locomanipulation_real", "odom_source": "odin1"},
                run_name="unit_x2",
            )
            base_ns = 1_000_000_000
            for i in range(60):
                t_ns = base_ns + i * 20_000_000
                cmd = [0.5, 0.0, 0.0, 0.64, 0.0] if 10 <= i < 50 else [0.0, 0.0, 0.0, 0.64, 0.0]
                writer.write_telemetry(
                    {
                        "mono_ns": t_ns,
                        "timestep": i,
                        "robot": "x2",
                        "mode": "RL_DEFAULT" if i >= 5 else "JOINT_DEFAULT",
                        "rl_active": i >= 5,
                        "locomotion_command": cmd,
                        "base_ang_vel": [0.0, 0.0, 0.0],
                        "waist_joint_names": ["waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint"],
                        "waist_dof_pos": [0.0, 0.0, 0.0],
                    }
                )
                writer.write_odom(
                    {
                        "mono_ns": t_ns,
                        "position": [0.5 * (i * 0.02), 0.0, 0.8],
                        "quaternion": [0.0, 0.0, 0.0, 1.0],
                        "linear_velocity": [0.0, 0.0, 0.0],
                        "angular_velocity": [0.0, 0.0, 0.0],
                        "valid": True,
                    }
                )
            writer.close()

            runs = list_runs(tmp)
            self.assertEqual(len(runs), 1)
            trace = load_run(runs[0], smooth_window_s=0.0)
            self.assertEqual(trace.odom_source, "odin1")
            self.assertEqual(len(trace.t_sec), 60)
            self.assertTrue(np.allclose(trace.act_vx[15:45], 0.5, atol=0.02))

            suggested = suggest_steady_segments(trace, margin_s=0.1, min_duration_s=0.3)
            self.assertEqual(len(suggested), 1)
            save_segments(runs[0], suggested)
            self.assertEqual(load_segments(runs[0]), suggested)

            result = analyze_segments(trace, suggested)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["num_segments"], 1)
            self.assertEqual(result["num_steady_segments"], 1)
            self.assertGreater(result["total_samples"], 0)
            self.assertLess(result["mae_vel_xy"], 0.02)
            self.assertLess(result["mae_ang_z"], 0.02)
            self.assertLess(result["mae_combined"], 0.03)

            # 2. G1 run
            g1_writer = EvalRunWriter(
                tmp,
                metadata={"robot": "g1", "config_name": "g1_23_locomanipulation_stiff_real", "odom_source": "unitree"},
                run_name="unit_g1",
            )
            for i in range(20):
                g1_writer.write_telemetry(
                    {
                        "mono_ns": base_ns + i * 20_000_000,
                        "timestep": i,
                        "robot": "g1",
                        "mode": "RL_DEFAULT",
                        "rl_active": True,
                        "locomotion_command": [0.4, 0.1, -0.2, 0.76, 0.0],
                        "base_pos": [0.4 * i * 0.02, 0.1 * i * 0.02, 0.76],
                        "base_quat": [0.0, 0.0, 0.0, 1.0],
                        "base_lin_vel": [0.39, 0.09, 0.0],
                        "base_ang_vel": [0.0, 0.0, -0.19],
                    }
                )
            g1_writer.close()
            g1_trace = load_run(g1_writer.run_dir)
            self.assertEqual(g1_trace.odom_source, "unitree")
            self.assertTrue(np.all(g1_trace.odom_valid))
            np.testing.assert_allclose(g1_trace.act_vx, 0.39, atol=1e-5)
            np.testing.assert_allclose(g1_trace.act_vyaw, -0.19, atol=1e-5)

            # Verify exact eval.py error formulas on G1 run (error = [-0.01, -0.01, +0.01])
            g1_eval = analyze_segments(
                g1_trace,
                [
                    {"id": "seg_1", "label": "steady", "kind": "steady", "t_start": 0.0, "t_end": 0.38},
                    {"id": "stop_1", "label": "stop", "kind": "stopping", "t_start": 0.0, "t_end": 0.38},
                ],
            )
            self.assertAlmostEqual(g1_eval["mae_vel_xy"], np.hypot(0.01, 0.01), places=4)
            self.assertAlmostEqual(g1_eval["mae_ang_z"], 0.01, places=4)
            self.assertAlmostEqual(g1_eval["mae_combined"], np.sqrt(3 * 0.01**2), places=4)
            expected_disp = np.hypot(0.4 * 19 * 0.02, 0.1 * 19 * 0.02)
            self.assertAlmostEqual(g1_eval["stopping_distance"], expected_disp, places=4)

    def test_parse_odometry_message_and_highfreq_defaults(self):
        from vel_eval.odin import Odin1SubscriberConfig, parse_odometry_message

        cfg = Odin1SubscriberConfig()
        self.assertEqual(cfg.topic, "/odin1/odometry_highfreq")
        self.assertEqual(cfg.qos_depth, 2000)
        self.assertEqual(cfg.qos_reliability, "reliable")
        self.assertTrue(cfg.background_spin)

        msg = SimpleNamespace(
            header=SimpleNamespace(stamp=SimpleNamespace(sec=12, nanosec=500_000_000), frame_id="odom"),
            child_frame_id="imu",
            pose=SimpleNamespace(
                pose=SimpleNamespace(
                    position=SimpleNamespace(x=1.0, y=-2.0, z=0.5),
                    orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=2.0),
                ),
                covariance=[0.01] + [0.0] * 35,
            ),
            twist=SimpleNamespace(
                twist=SimpleNamespace(
                    linear=SimpleNamespace(x=0.4, y=0.0, z=0.0),
                    angular=SimpleNamespace(x=0.0, y=0.0, z=0.2),
                )
            ),
        )
        parsed = parse_odometry_message(msg, rx_mono_ns=12345)
        self.assertTrue(parsed["valid"])
        self.assertEqual(parsed["frame_id"], "odom")
        self.assertEqual(parsed["child_frame_id"], "imu")
        self.assertAlmostEqual(parsed["quaternion"][3], 1.0)
        self.assertAlmostEqual(parsed["header_stamp_sec"], 12.5)
        self.assertAlmostEqual(parsed["pose_cov0"], 0.01)

    def test_400hz_odin_highfreq_reconstruction_and_smoothing(self):
        from vel_eval.storage import EvalRunWriter, load_run

        with tempfile.TemporaryDirectory() as tmp:
            writer = EvalRunWriter(
                tmp,
                metadata={
                    "robot": "x2",
                    "robot_variant": "x2_31dof",
                    "odom_source": "odin1",
                    "odom_topic": "/odin1/odometry_highfreq",
                },
            )
            base_ns = 10_000_000_000
            # 2 seconds: 50 Hz telemetry (100 samples), 400 Hz Odin1 (800 samples)
            for i in range(100):
                writer.write_telemetry(
                    {
                        "mono_ns": base_ns + i * 20_000_000,
                        "timestep": i,
                        "robot": "x2",
                        "robot_variant": "x2_31dof",
                        "mode": "RL_DEFAULT",
                        "rl_active": True,
                        "locomotion_command": [0.45, 0.0, 0.0, 0.64, 0.0],
                        "base_ang_vel": [0.0, 0.0, 0.0],
                        "waist_joint_names": ["waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint"],
                        "waist_dof_pos": [0.0, 0.0, 0.0],
                    }
                )
            for j in range(800):
                t_s = j * 0.0025
                writer.write_odom(
                    {
                        "mono_ns": base_ns + int(j * 2_500_000),
                        "position": [0.45 * t_s, 0.0, 0.8],
                        "quaternion": [0.0, 0.0, 0.0, 1.0],
                        "linear_velocity": [0.45, 0.0, 0.0],
                        "angular_velocity": [0.0, 0.0, 0.0],
                        "valid": True,
                    }
                )
            writer.close()

            trace = load_run(writer.run_dir, smooth_window_s=0.10)
            self.assertGreater(trace.odom_rate_hz, 390.0)
            self.assertEqual(trace.odom_count, 800)
            self.assertTrue(np.all(trace.odom_valid[2:-2]))
            np.testing.assert_allclose(trace.act_vx[5:-5], 0.45, atol=0.01)


@unittest.skipUnless(_torch_available(), "requires RoboJuDo conda environment with torch")
class TestPipelineEvalTelemetryPublisher(unittest.TestCase):
    def test_pipeline_cfg_enables_eval_telemetry_by_default(self):
        from robojudo.config.g1.g1_cfg import (
            g1_23_locomanipulation_default_real,
            g1_23_locomanipulation_stiff_real,
            g1_29_locomanipulation_stiff_real,
        )
        from robojudo.config.g1.g1_loco_mimic_cfg import (
            g1_23_locomanipulation_locomimic_real,
            g1_29_locomanipulation_locomimic_real,
        )
        from robojudo.config.x2.x2_cfg import x2_locomanipulation_real, x2_omnihand_locomanipulation_real

        for cfg_cls, expected_robot, expected_dofs, expected_odom in (
            (g1_23_locomanipulation_default_real, "g1", 23, "UNITREE"),
            (g1_23_locomanipulation_stiff_real, "g1", 23, "UNITREE"),
            (g1_29_locomanipulation_stiff_real, "g1", 29, "UNITREE"),
            (g1_23_locomanipulation_locomimic_real, "g1", 23, "UNITREE"),
            (g1_29_locomanipulation_locomimic_real, "g1", 29, "UNITREE"),
            (x2_locomanipulation_real, "x2", 31, "NONE"),
            (x2_omnihand_locomanipulation_real, "x2", 31, "NONE"),
        ):
            with self.subTest(config=cfg_cls.__name__):
                cfg = cfg_cls()
                self.assertTrue(cfg.eval_telemetry.enabled)
                self.assertEqual(cfg.robot, expected_robot)
                self.assertEqual(cfg.env.dof.num_dofs, expected_dofs)
                self.assertEqual(cfg.env.odometry_type, expected_odom)

    def test_g1_23_and_29_dof_variant_detection_and_dry_run_safety(self):
        from robojudo.config.g1.env.g1_env_cfg import G1_23DoF, G1_29DoF
        from robojudo.tools.eval_telemetry import EvalTelemetryCfg, EvalTelemetryPublisher

        for dof_cfg, expected_variant, expected_waist in (
            (G1_23DoF(), "g1_23dof", ["waist_yaw_joint"]),
            (G1_29DoF(), "g1_29dof", ["waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint"]),
        ):
            pub = EvalTelemetryPublisher(EvalTelemetryCfg(enabled=False), robot="g1")
            pub.configure_joints(dof_cfg.joint_names)
            self.assertEqual(pub.robot_variant, expected_variant)
            self.assertEqual(pub.env_num_dofs, dof_cfg.num_dofs)
            self.assertEqual(pub._waist_joint_names, expected_waist)

    def test_publisher_emits_nonblocking_msgpack_and_handles_port_conflict(self):
        from robojudo.tools.eval_telemetry import EvalTelemetryCfg, EvalTelemetryPublisher

        pub = EvalTelemetryPublisher(
            EvalTelemetryCfg(endpoint="tcp://127.0.0.1:15570"),
            robot="x2",
            config_name="x2_locomanipulation_real",
            policy_freq=50.0,
        )
        self.assertTrue(pub.enabled)

        # Second publisher on the same endpoint must degrade cleanly instead of raising
        conflict_pub = EvalTelemetryPublisher(
            EvalTelemetryCfg(endpoint="tcp://127.0.0.1:15570"),
            robot="x2",
        )
        self.assertFalse(conflict_pub.enabled)

        sub = zmq.Context.instance().socket(zmq.SUB)
        sub.setsockopt(zmq.LINGER, 0)
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.setsockopt(zmq.RCVTIMEO, 1000)
        sub.connect("tcp://127.0.0.1:15570")
        time.sleep(0.05)  # allow ZMQ PUB/SUB subscription handshake

        try:
            pub.configure_joints(["left_hip_pitch_joint", "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint"])
            env_data = SimpleNamespace(
                dof_pos=np.array([0.1, 0.2, -0.05, 0.03], dtype=np.float32),
                dof_vel=np.array([0.0, 0.1, 0.0, 0.0], dtype=np.float32),
                base_pos=None,
                base_quat=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                base_lin_vel=None,
                base_ang_vel=np.array([0.0, 0.0, 0.12], dtype=np.float32),
            )
            sent = pub.publish(
                env_data=env_data,
                extras={"locomotion_command": np.array([0.5, -0.1, 0.2, 0.64, 0.0], dtype=np.float32)},
                timestep=42,
                mode="RL_DEFAULT",
                rl_active=True,
            )
            self.assertTrue(sent)
            packet = msgpack.unpackb(sub.recv(), raw=False)
            self.assertEqual(packet["robot"], "x2")
            self.assertEqual(packet["mode"], "RL_DEFAULT")
            self.assertTrue(packet["rl_active"])
            self.assertEqual(packet["timestep"], 42)
            np.testing.assert_allclose(packet["locomotion_command"], [0.5, -0.1, 0.2, 0.64, 0.0], atol=1e-5)
            np.testing.assert_allclose(packet["waist_dof_pos"], [0.2, -0.05, 0.03], atol=1e-5)
        finally:
            sub.close(linger=0)
            pub.close()
            conflict_pub.close()

    def test_publisher_swallows_unexpected_publish_errors_without_crashing(self):
        from robojudo.tools.eval_telemetry import EvalTelemetryCfg, EvalTelemetryPublisher

        pub = EvalTelemetryPublisher(
            EvalTelemetryCfg(endpoint="tcp://127.0.0.1:15571"),
            robot="g1",
            config_name="g1_29_locomanipulation_stiff_real",
        )
        self.assertTrue(pub.enabled)
        try:
            pub.configure_joints(["left_hip_pitch_joint", "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint"])

            # 1. Mismatched dof_pos length (IndexError) must return False without raising
            bad_env_data = SimpleNamespace(
                dof_pos=np.array([0.1], dtype=np.float32),
                dof_vel=np.array([0.0], dtype=np.float32),
            )
            self.assertFalse(
                pub.publish(
                    env_data=bad_env_data,
                    extras={"locomotion_command": [0.2, 0.0, 0.0]},
                    timestep=1,
                    mode="RL_DEFAULT",
                    rl_active=True,
                )
            )
            self.assertTrue(pub._publish_error_logged)

            # 2. Unexpected ZMQError on send must also return False without raising
            class _FailingSocket:
                def send(self, *_args, **_kwargs):
                    raise zmq.ZMQError("simulated send error")

                def close(self, linger=0):
                    del linger

            real_socket = pub._socket
            pub._socket = _FailingSocket()
            try:
                good_env_data = SimpleNamespace(
                    dof_pos=np.zeros(4, dtype=np.float32),
                    dof_vel=np.zeros(4, dtype=np.float32),
                )
                self.assertFalse(
                    pub.publish(
                        env_data=good_env_data,
                        extras={"locomotion_command": [0.2, 0.0, 0.0]},
                        timestep=2,
                        mode="RL_DEFAULT",
                        rl_active=True,
                    )
                )
            finally:
                pub._socket = real_socket
        finally:
            pub.close()


@unittest.skipUnless(_dash_available(), "requires dash and plotly")
class TestEvalVelocityUi(unittest.TestCase):
    def test_dash_app_and_figures_build_cleanly(self):
        from eval_velocity_ui import build_auxiliary_figure, build_velocity_figure, create_app
        from vel_eval.storage import EvalRunWriter, load_run

        with tempfile.TemporaryDirectory() as tmp:
            writer = EvalRunWriter(tmp, metadata={"robot": "g1", "odom_source": "unitree"})
            for i in range(10):
                writer.write_telemetry(
                    {
                        "mono_ns": 1_000_000_000 + i * 20_000_000,
                        "timestep": i,
                        "robot": "g1",
                        "mode": "RL_DEFAULT",
                        "rl_active": True,
                        "locomotion_command": [0.3, 0.0, 0.0, 0.76, 0.0],
                        "base_pos": [0.01 * i, 0.0, 0.76],
                        "base_quat": [0.0, 0.0, 0.0, 1.0],
                        "base_lin_vel": [0.28, 0.0, 0.0],
                        "base_ang_vel": [0.0, 0.0, 0.0],
                    }
                )
            writer.close()

            trace = load_run(writer.run_dir)
            segments = [{"id": "seg_1", "label": "steady_1", "t_start": 0.02, "t_end": 0.14}]
            vel_fig = build_velocity_figure(trace, segments)
            aux_fig = build_auxiliary_figure(trace, segments)
            self.assertGreater(len(vel_fig.data), 0)
            self.assertGreater(len(aux_fig.data), 0)

            app = create_app(tmp)
            self.assertIsNotNone(app.layout)


if __name__ == "__main__":
    unittest.main()
