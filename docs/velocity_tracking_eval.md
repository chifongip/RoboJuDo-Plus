# Root Velocity Tracking Evaluation Guide

This guide covers the end-to-end workflow for real-robot root velocity tracking evaluation in RoboJuDo-Plus—from out-of-process data collection to local browser visualization, segment selection, and metric computation.

Supported configurations:

- **Unitree G1 (23-DOF / 29-DOF)**: uses `UnitreeCppEnv` (`odometry_type="UNITREE"`) for `rt/odommodestate` and IMU gyroscope data.
- **X2**: uses an external **Odin1** sensor in pure-odometry mode via ROS 2 (`/odin1/odometry_highfreq`) because X2 does not provide native odometry (`odometry_type="NONE"`).
- **Locomanipulation / Arm Observer**: compatible with standard locomanipulation configs and arm observer presets (such as `g1_23_locomanipulation_locomimic_real_observer`, `g1_29_locomanipulation_locomimic_real_observer`, and `x2_locomimic_real_observer`).

---

## 1. Architecture Overview

Data collection and analysis are decoupled from the real-time control loop so evaluation runs safely outside the policy process:

1. **Main Control Pipeline (`scripts/run_pipeline.py`)**
   - Always enables a passive, non-blocking `ZMQ PUB` telemetry publisher (`EvalTelemetryPublisher` in [eval_telemetry.py](../robojudo/tools/eval_telemetry.py)) by default on `tcp://127.0.0.1:5570` (`send_hwm=100`).
   - Publishes 50 Hz msgpack records containing `cmd_vel` (`[vx, vy, vyaw]`), control mode, joint positions/velocities, waist joints, IMU gyroscope, and Unitree SDK odometry (on G1).

2. **Standalone Collector (`scripts/collect_vel_eval.py`)**
   - Runs in a separate process (no `torch` dependency, so it can run under system Python with ROS 2 Humble `rclpy`).
   - Subscribes to the ZMQ telemetry stream and, when configured for X2, simultaneously records high-frequency Odin1 odometry from `/odin1/odometry_highfreq` (~400 Hz).
   - Writes raw streams into `logs/vel_eval/<robot_variant>_<yymmdd-HHMMSS>[_<run_name>]/` as `metadata.json` and `trace.msgpack`.

3. **Offline Analysis & Local Browser UI (`scripts/eval_velocity_ui.py`)**
   - Visualizes `vx`, `vy`, and `vyaw` (commanded vs. actual) in a local Dash + Plotly browser UI (`http://127.0.0.1:8050`).
   - Reconstructs X2 pelvis velocity offline from Odin1 IMU poses using the calibrated torso-to-Odin extrinsics and waist kinematics (`waist_yaw_joint`, `waist_pitch_joint`, `waist_roll_joint`) in [kinematics.py](../scripts/vel_eval/kinematics.py).
   - Supports interactive drag-selection and auto-suggestion of `steady` and `stopping` segments (saved to `segments.json`), then computes tracking and stopping metrics aligned with `/home/ubuntu/LocoMani-SuperMimic/unitree_rl_mjlab/scripts/eval.py`.

---

## 2. Prerequisites & Environments

### 2.1 Control Pipeline Environment

Run `scripts/run_pipeline.py` in your normal RoboJuDo Python environment (for example `robojudo-plus`) with `pyzmq` and `msgpack` installed.

### 2.2 Collector Environment

`scripts/collect_vel_eval.py` and `scripts/vel_eval/` do **not** import `robojudo` (or `torch`), allowing them to run directly with `/usr/bin/python3`:

- **G1**: requires `pyzmq` and `msgpack`.
- **X2**: requires `pyzmq`, `msgpack`, and a sourced ROS 2 Humble environment (`rclpy` + `nav_msgs`).

### 2.3 Odin1 Setup (X2 Only)

Ensure the Odin1 ROS 2 driver (`/home/ubuntu/x2_ws/src/odin_ros_driver`) is configured for pure-odometry mode in `/home/ubuntu/x2_ws/src/odin_ros_driver/config/control_command.yaml`:

- `sendodom: 1`
- `custom_map_mode: 0` (Odometry mode)

The collector expects `/odin1/odometry_highfreq` (`nav_msgs/msg/Odometry`) with:

- `header.frame_id == "odom"`
- `child_frame_id == "imu"`
- QoS `RELIABLE`, depth `2000`

Calibrated `torso_to_odin_imu` extrinsics are loaded from `/home/ubuntu/x2_ws/src/x2_description/urdf/x2_ultra.urdf` (also embedded in [kinematics.py](../scripts/vel_eval/kinematics.py)).

### 2.4 Local Browser UI Environment

`scripts/eval_velocity_ui.py` requires `dash`, `plotly`, `numpy`, and `msgpack` (for example in the `robojudo-plus` conda environment or any local environment where those packages are installed).

---

## 3. Data Collection

### 3.1 Unitree G1 (23-DOF / 29-DOF)

1. Start the real-robot control pipeline in Terminal 1 (choose the config matching your robot and policy):

   ```bash
   python scripts/run_pipeline.py -c g1_29_locomanipulation_stiff_real
   # Or 23-DOF / observer variants, e.g.:
   # python scripts/run_pipeline.py -c g1_23_locomanipulation_stiff_real
   # python scripts/run_pipeline.py -c g1_29_locomanipulation_locomimic_real_observer
   ```

2. Start the collector in Terminal 2:

   ```bash
   python3 scripts/collect_vel_eval.py --robot g1 --run-name g1_test
   ```

   With `--robot auto` (default), the collector auto-detects the robot variant (`g1_23dof` or `g1_29dof`) and selects `odom_source=unitree` once the first telemetry packet arrives.

3. Press `Ctrl+C` in the collector terminal when the trial finishes to flush and finalize `metadata.json` and `trace.msgpack`.

### 3.2 X2 + Odin1

1. Start the Odin1 ROS 2 driver in Terminal 1:

   ```bash
   source /opt/ros/humble/setup.bash
   source /home/ubuntu/x2_ws/install/setup.bash
   ros2 launch odin_ros_driver odin1_ros2.launch.py
   ```

   Verify `/odin1/odometry_highfreq` is publishing at ~400 Hz (`ros2 topic hz /odin1/odometry_highfreq`) before collecting.

2. Start the X2 control pipeline in Terminal 2:

   ```bash
   python scripts/run_pipeline.py -c x2_locomimic_real
   # Or with arm observer:
   # python scripts/run_pipeline.py -c x2_locomimic_real_observer
   ```

3. Start the collector in Terminal 3 (with ROS 2 sourced):

   ```bash
   source /opt/ros/humble/setup.bash
   /usr/bin/python3 scripts/collect_vel_eval.py --robot x2 --run-name x2_test
   ```

4. Drive the robot through steady velocity segments and stopping transitions, then press `Ctrl+C` in Terminal 3 to save the run.

### 3.3 Collector CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--robot` | `auto` | Robot type: `auto`, `g1`, `g1_23`, `g1_29`, `x2`. |
| `--odom-source` | `auto` | Odometry source: `auto`, `unitree`, `odin1`, `none`. |
| `--odom-topic` | `/odin1/odometry_highfreq` | ROS 2 odometry topic for Odin1. |
| `--zmq-endpoint` | `tcp://127.0.0.1:5570` | ZMQ PUB endpoint exposed by `run_pipeline.py`. |
| `--qos-reliability` | `reliable` | ROS 2 subscription reliability (`reliable` or `best_effort`). |
| `--qos-depth` | `2000` | ROS 2 subscription queue depth. |
| `--expected-frame-id` | `odom` | Expected Odin1 `header.frame_id`. |
| `--expected-child-frame-id` | `imu` | Expected Odin1 `child_frame_id`. |
| `--out-dir` | `logs/vel_eval` | Root directory where run folders are created. |
| `--run-name` | `""` | Optional suffix appended to `<robot_variant>_<yymmdd-HHMMSS>`. |
| `--note` | `""` | Optional note saved in `metadata.json`. |
| `--allow-no-odom` | `false` | Allow saving even if no odometry packets arrive. |

Each saved run directory has the following structure:

```text
logs/vel_eval/<robot_variant>_<yymmdd-HHMMSS>[_<run_name>]/
├── metadata.json
├── trace.msgpack
└── segments.json      # Created when segments are saved in the UI
```

---

## 4. Visualization, Segment Selection & Evaluation

Copy `logs/vel_eval/` to your workstation if needed, or launch the UI directly on the local machine:

```bash
python scripts/eval_velocity_ui.py --data-dir logs/vel_eval
```

Common flags:

- `--data-dir`: directory containing recorded runs (default: `logs/vel_eval`).
- `--host`: bind address (default: `127.0.0.1`).
- `--port`: server port (default: `8050`).
- `--no-browser`: do not open the browser tab automatically.

### 4.1 Selecting Steady and Stopping Segments

1. Select a recorded run from the **Run** dropdown (click **Refresh Runs** after adding new logs).
2. Adjust view options as needed:
   - **RL_DEFAULT only**: mask out non-`RL_DEFAULT` modes (recommended to exclude startup/hold transitions).
   - **Show IMU gyro z**: overlay raw IMU angular velocity for yaw-rate cross-checking.
   - **X2 Pose Diff Smoothing (s)**: moving-window smoothing duration (`0.00` to `0.30` s, default `0.10` s) applied when differentiating Odin1 poses to pelvis linear/angular velocity.
3. Define evaluation intervals using either method:
   - **Manual drag-select**: drag horizontally across any subplot (`vx`, `vy`, or `vyaw`) to pick `[t_start, t_end]`, choose **Kind** (`steady` shown in green, `stopping` shown in orange), optionally enter a **Label**, and click **Add Segment**.
   - **Auto-suggest**: click **Suggest Steady** to detect constant non-zero command plateaus (trimming `0.4` s margins by default, min duration `1.0` s), or **Suggest Stop** to detect high-to-zero command transitions (`2.5` s window).
4. Review or fine-tune rows directly in the editable segments table (`ID`, `Kind`, `Label`, `t_start (s)`, `t_end (s)`), then click **Save Segments** to persist `segments.json` inside the run directory.

### 4.2 Metrics Computed (`Run Analysis`)

Clicking **Run Analysis** evaluates the active segments (if no `steady` segment is defined, `RL_DEFAULT` samples are analyzed as fallback) using [analysis.py](../scripts/vel_eval/analysis.py), matching `/home/ubuntu/LocoMani-SuperMimic/unitree_rl_mjlab/scripts/eval.py`:

- **Steady Velocity Tracking Metrics**:
  - `mae_vel_xy` (m/s): mean of `||actual_xy - cmd_xy||_2` across samples in each `steady` segment.
  - `mae_ang_z` (rad/s): mean of `|actual_yaw - cmd_yaw|`.
  - `mae_combined`: mean of `||[vx_err, vy_err, vyaw_err]||_2`.
  - Diagnostics: per-axis `mae_vx`, `mae_vy`, `rmse_vel_xy`, `rmse_ang_z`, and sample-weighted `pooled_mae_*` across all `steady` segments.
- **Stopping Metrics**:
  - `stopping_distance` (m): `||pos_xy(t_end) - pos_xy(t_start)||_2` for each `stopping` segment.

---

## 5. Troubleshooting

- **No telemetry samples received by collector**: confirm `scripts/run_pipeline.py` is running and `--zmq-endpoint` matches (`tcp://127.0.0.1:5570` by default). Note that `--robot auto` waits for the first telemetry packet before initializing Odin1; pass `--robot x2` explicitly if you want Odin1 checks to start immediately.
- **No Odin1 packets on X2**: verify `ros2 topic hz /odin1/odometry_highfreq`, confirm `sendodom: 1` and `custom_map_mode: 0` in `control_command.yaml`, and check `frame_id` (`odom`) and `child_frame_id` (`imu`) match `--expected-frame-id` / `--expected-child-frame-id`.
- **UI fails to import `dash` or `plotly`**: run `scripts/eval_velocity_ui.py` inside an environment with `dash` and `plotly` installed (separate from `/usr/bin/python3` if ROS 2 uses system Python).
