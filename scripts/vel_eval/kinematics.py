"""Pure-NumPy rigid-body kinematics and X2 Odin1 -> pelvis velocity reconstruction.

Extrinsic and waist joint constants are taken directly from:
/home/ubuntu/x2_ws/src/x2_description/urdf/x2_ultra.urdf
"""

from __future__ import annotations

import math

import numpy as np

# Waist kinematic chain from pelvis -> torso_link (x2_ultra.urdf)
X2_WAIST_YAW_XYZ = (0.0, 0.0, 0.0670600000000297)
X2_WAIST_PITCH_XYZ = (0.0, 0.0, 0.0880106468356499)
X2_WAIST_ROLL_XYZ = (0.0, 0.0, 0.0)

# Fixed mounting transforms from torso_link -> odin_imu -> odin_lidar (x2_ultra.urdf)
X2_TORSO_TO_ODIN_IMU_XYZ = (
    0.073728756432203724,
    -0.039674780144805827,
    0.51915152265257081,
)
X2_TORSO_TO_ODIN_IMU_RPY = (
    -0.01711252161252139,
    -0.11609987408780399,
    0.02954819634020793,
)
X2_ODIN_IMU_TO_LIDAR_XYZ = (-0.02663, 0.03447, 0.02174)
X2_ODIN_IMU_TO_LIDAR_RPY = (0.0, 0.0, 0.0)


def x2_default_extrinsics() -> dict:
    """Return calibrated X2 Odin1 URDF extrinsics metadata."""
    return {
        "urdf_source": "/home/ubuntu/x2_ws/src/x2_description/urdf/x2_ultra.urdf",
        "active_sensor_frame": "odin_imu",
        "driver_child_frame_id": "imu",
        "torso_to_odin_imu_xyz": list(X2_TORSO_TO_ODIN_IMU_XYZ),
        "torso_to_odin_imu_rpy": list(X2_TORSO_TO_ODIN_IMU_RPY),
        "odin_imu_to_lidar_xyz": list(X2_ODIN_IMU_TO_LIDAR_XYZ),
        "odin_imu_to_lidar_rpy": list(X2_ODIN_IMU_TO_LIDAR_RPY),
        "waist_yaw_xyz": list(X2_WAIST_YAW_XYZ),
        "waist_pitch_xyz": list(X2_WAIST_PITCH_XYZ),
        "waist_roll_xyz": list(X2_WAIST_ROLL_XYZ),
    }


def rpy_to_matrix(rpy: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    """Convert URDF roll-pitch-yaw (extrinsic XYZ / intrinsic ZYX) to a 3x3 rotation matrix."""
    roll, pitch, yaw = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def make_transform(xyz: tuple[float, float, float] | np.ndarray, rot: np.ndarray) -> np.ndarray:
    """Build a 4x4 homogeneous transform from translation and 3x3 rotation."""
    tf = np.eye(4, dtype=np.float64)
    tf[:3, :3] = rot
    tf[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return tf


def invert_transform(tf: np.ndarray) -> np.ndarray:
    """Invert a 4x4 rigid-body transform."""
    rot_t = tf[:3, :3].T
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = rot_t
    inv[:3, 3] = -rot_t @ tf[:3, 3]
    return inv


def quat_normalize(quat: np.ndarray) -> np.ndarray:
    """Normalize a quaternion [x, y, z, w]."""
    q = np.asarray(quat, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / norm


def quat_xyzw_to_matrix(quat: np.ndarray) -> np.ndarray:
    """Convert quaternion [x, y, z, w] to a 3x3 rotation matrix."""
    x, y, z, w = quat_normalize(quat)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def matrix_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to unit quaternion [x, y, z, w]."""
    trace = float(rot[0, 0] + rot[1, 1] + rot[2, 2])
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (rot[2, 1] - rot[1, 2]) / s
        y = (rot[0, 2] - rot[2, 0]) / s
        z = (rot[1, 0] - rot[0, 1]) / s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = 2.0 * math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2])
        w = (rot[2, 1] - rot[1, 2]) / s
        x = 0.25 * s
        y = (rot[0, 1] + rot[1, 0]) / s
        z = (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = 2.0 * math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2])
        w = (rot[0, 2] - rot[2, 0]) / s
        x = (rot[0, 1] + rot[1, 0]) / s
        y = 0.25 * s
        z = (rot[1, 2] + rot[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1])
        w = (rot[1, 0] - rot[0, 1]) / s
        x = (rot[0, 2] + rot[2, 0]) / s
        y = (rot[1, 2] + rot[2, 1]) / s
        z = 0.25 * s
    return quat_normalize(np.array([x, y, z, w], dtype=np.float64))


def quat_slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical linear interpolation between two [x, y, z, w] quaternions."""
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        return quat_normalize((1.0 - alpha) * q0 + alpha * q1)
    theta_0 = math.acos(min(1.0, max(-1.0, dot)))
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * alpha
    s0 = math.sin(theta_0 - theta) / sin_theta_0
    s1 = math.sin(theta) / sin_theta_0
    return quat_normalize(s0 * q0 + s1 * q1)


def quat_to_yaw(quat: np.ndarray) -> float:
    """Extract yaw angle (rad) from [x, y, z, w] quaternion."""
    x, y, z, w = quat_normalize(quat)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def x2_pelvis_to_torso_matrix(waist_yaw: float, waist_pitch: float, waist_roll: float) -> np.ndarray:
    """Compute T_pelvis_torso (4x4) from X2 waist joint angles."""
    tf_yaw = make_transform(X2_WAIST_YAW_XYZ, rpy_to_matrix((0.0, 0.0, waist_yaw)))
    tf_pitch = make_transform(X2_WAIST_PITCH_XYZ, rpy_to_matrix((0.0, waist_pitch, 0.0)))
    tf_roll = make_transform(X2_WAIST_ROLL_XYZ, rpy_to_matrix((waist_roll, 0.0, 0.0)))
    return tf_yaw @ tf_pitch @ tf_roll


def x2_torso_to_odin_imu_matrix(
    torso_to_sensor_xyz: tuple[float, float, float] | np.ndarray = X2_TORSO_TO_ODIN_IMU_XYZ,
    torso_to_sensor_rpy: tuple[float, float, float] | np.ndarray = X2_TORSO_TO_ODIN_IMU_RPY,
) -> np.ndarray:
    """Return fixed 4x4 transform T_torso_odin_imu."""
    return make_transform(torso_to_sensor_xyz, rpy_to_matrix(torso_to_sensor_rpy))


def odin_pose_to_pelvis_pose(
    sensor_pos: np.ndarray,
    sensor_quat_xyzw: np.ndarray,
    waist_pos: np.ndarray | None = None,
    torso_to_sensor_tf: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform world->odin_imu pose into world->pelvis pose."""
    if torso_to_sensor_tf is None:
        torso_to_sensor_tf = x2_torso_to_odin_imu_matrix()
    if waist_pos is None:
        wy, wp, wr = 0.0, 0.0, 0.0
    else:
        wy, wp, wr = float(waist_pos[0]), float(waist_pos[1]), float(waist_pos[2])
    tf_pelvis_torso = x2_pelvis_to_torso_matrix(wy, wp, wr)
    tf_pelvis_sensor = tf_pelvis_torso @ torso_to_sensor_tf
    tf_world_sensor = make_transform(sensor_pos, quat_xyzw_to_matrix(sensor_quat_xyzw))
    tf_world_pelvis = tf_world_sensor @ invert_transform(tf_pelvis_sensor)
    return tf_world_pelvis[:3, 3].copy(), matrix_to_quat_xyzw(tf_world_pelvis[:3, :3])


def _zero_phase_smooth(values: np.ndarray, t_sec: np.ndarray, window_s: float) -> np.ndarray:
    """Apply symmetric triangular kernel smoothing in time (zero phase lag)."""
    if window_s <= 0.0 or len(t_sec) < 3:
        return values.copy()
    half_w = 0.5 * window_s
    starts = np.searchsorted(t_sec, t_sec - half_w, side="left")
    ends = np.searchsorted(t_sec, t_sec + half_w, side="right")
    out = np.empty_like(values, dtype=np.float64)
    for i, t_i in enumerate(t_sec):
        s_idx = int(starts[i])
        e_idx = int(ends[i])
        if e_idx <= s_idx:
            out[i] = values[i]
            continue
        weights = 1.0 - np.abs(t_sec[s_idx:e_idx] - t_i) / max(half_w, 1e-9)
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12:
            out[i] = values[i]
        else:
            out[i] = np.sum(values[s_idx:e_idx] * weights[:, None], axis=0) / w_sum
    return out


def _finite_diff_time(values: np.ndarray, t_sec: np.ndarray) -> np.ndarray:
    """Non-uniform central finite difference along axis 0."""
    n = len(t_sec)
    if n < 2:
        return np.zeros_like(values, dtype=np.float64)
    grad = np.zeros_like(values, dtype=np.float64)
    dt_fwd = max(float(t_sec[1] - t_sec[0]), 1e-6)
    grad[0] = (values[1] - values[0]) / dt_fwd
    dt_bwd = max(float(t_sec[-1] - t_sec[-2]), 1e-6)
    grad[-1] = (values[-1] - values[-2]) / dt_bwd
    if n > 2:
        dt_span = np.maximum(t_sec[2:] - t_sec[:-2], 1e-6)
        grad[1:-1] = (values[2:] - values[:-2]) / dt_span[:, None]
    return grad


def _body_ang_vel_from_matrices(rot_mats: np.ndarray, t_sec: np.ndarray) -> np.ndarray:
    """Estimate body-frame angular velocity [wx, wy, wz] from R_world_body(t)."""
    n = len(t_sec)
    ang_vel = np.zeros((n, 3), dtype=np.float64)
    if n < 2:
        return ang_vel
    for i in range(n):
        if i == 0:
            i0, i1 = 0, 1
        elif i == n - 1:
            i0, i1 = n - 2, n - 1
        else:
            i0, i1 = i - 1, i + 1
        dt = float(t_sec[i1] - t_sec[i0])
        if dt <= 1e-6:
            continue
        r_rel = rot_mats[i0].T @ rot_mats[i1]
        trace_val = max(-1.0, min(1.0, 0.5 * (float(np.trace(r_rel)) - 1.0)))
        angle = math.acos(trace_val)
        if angle < 1e-9:
            omega = (
                np.array(
                    [
                        r_rel[2, 1] - r_rel[1, 2],
                        r_rel[0, 2] - r_rel[2, 0],
                        r_rel[1, 0] - r_rel[0, 1],
                    ],
                    dtype=np.float64,
                )
                * 0.5
                / dt
            )
        else:
            scale = angle / (2.0 * math.sin(angle) * dt)
            omega = (
                np.array(
                    [
                        r_rel[2, 1] - r_rel[1, 2],
                        r_rel[0, 2] - r_rel[2, 0],
                        r_rel[1, 0] - r_rel[0, 1],
                    ],
                    dtype=np.float64,
                )
                * scale
            )
        # Project from midpoint orientation back to sample i orientation if needed;
        # for small dt between frames, R_i0 ~ R_i so omega is already body-frame.
        ang_vel[i] = omega
    return ang_vel


def reconstruct_x2_pelvis_trajectory(
    *,
    t_tel_sec: np.ndarray,
    waist_dof_pos: np.ndarray,
    odom_t_sec: np.ndarray,
    odom_pos: np.ndarray,
    odom_quat: np.ndarray,
    odom_valid_raw: np.ndarray,
    torso_to_sensor_xyz: tuple[float, float, float] | np.ndarray = X2_TORSO_TO_ODIN_IMU_XYZ,
    torso_to_sensor_rpy: tuple[float, float, float] | np.ndarray = X2_TORSO_TO_ODIN_IMU_RPY,
    max_gap_s: float = 0.25,
    smooth_window_s: float = 0.10,
) -> dict[str, np.ndarray]:
    """Interpolate Odin1 odometry onto telemetry timestamps and transform to X2 pelvis.

    Returns pelvis positions, quaternions, body-frame linear velocity, body-frame
    angular velocity, validity mask, and nearest odom age in milliseconds.
    """
    n = len(t_tel_sec)
    pelvis_pos = np.full((n, 3), np.nan, dtype=np.float64)
    pelvis_quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), (n, 1))
    lin_vel_body = np.full((n, 3), np.nan, dtype=np.float64)
    ang_vel_body = np.full((n, 3), np.nan, dtype=np.float64)
    valid_mask = np.zeros(n, dtype=bool)
    age_ms = np.full(n, np.nan, dtype=np.float64)

    if n == 0 or len(odom_t_sec) == 0:
        return {
            "pelvis_pos": pelvis_pos,
            "pelvis_quat": pelvis_quat,
            "lin_vel_body": lin_vel_body,
            "ang_vel_body": ang_vel_body,
            "valid": valid_mask,
            "age_ms": age_ms,
        }

    # Filter to valid odom samples sorted in ascending time
    good = np.asarray(odom_valid_raw, dtype=bool)
    if not np.any(good):
        return {
            "pelvis_pos": pelvis_pos,
            "pelvis_quat": pelvis_quat,
            "lin_vel_body": lin_vel_body,
            "ang_vel_body": ang_vel_body,
            "valid": valid_mask,
            "age_ms": age_ms,
        }

    ot = np.asarray(odom_t_sec[good], dtype=np.float64)
    op = np.asarray(odom_pos[good], dtype=np.float64)
    oq = np.asarray(odom_quat[good], dtype=np.float64)
    order = np.argsort(ot, kind="stable")
    ot, op, oq = ot[order], op[order], oq[order]

    # Deduplicate identical timestamps
    keep = np.concatenate(([True], np.diff(ot) > 1e-7))
    ot, op, oq = ot[keep], op[keep], oq[keep]

    tf_torso_sensor = x2_torso_to_odin_imu_matrix(torso_to_sensor_xyz, torso_to_sensor_rpy)
    rot_mats = np.zeros((n, 3, 3), dtype=np.float64)
    right_indices = np.searchsorted(ot, t_tel_sec, side="right")

    for i, t_i in enumerate(t_tel_sec):
        idx_right = int(right_indices[i])
        if idx_right == 0:
            nearest_dt = abs(float(ot[0] - t_i))
            age_ms[i] = (t_i - ot[0]) * 1000.0
            if nearest_dt > max_gap_s:
                continue
            s_pos = op[0]
            s_quat = oq[0]
        elif idx_right >= len(ot):
            nearest_dt = abs(float(t_i - ot[-1]))
            age_ms[i] = (t_i - ot[-1]) * 1000.0
            if nearest_dt > max_gap_s:
                continue
            s_pos = op[-1]
            s_quat = oq[-1]
        else:
            t0, t1 = float(ot[idx_right - 1]), float(ot[idx_right])
            gap = t1 - t0
            age_ms[i] = (t_i - t0) * 1000.0
            if gap > max_gap_s:
                continue
            alpha = (float(t_i) - t0) / max(gap, 1e-9)
            s_pos = (1.0 - alpha) * op[idx_right - 1] + alpha * op[idx_right]
            s_quat = quat_slerp(oq[idx_right - 1], oq[idx_right], alpha)

        w_pos = waist_dof_pos[i] if waist_dof_pos is not None and len(waist_dof_pos) == n else None
        p_pos, p_quat = odin_pose_to_pelvis_pose(s_pos, s_quat, w_pos, tf_torso_sensor)
        pelvis_pos[i] = p_pos
        pelvis_quat[i] = p_quat
        rot_mats[i] = quat_xyzw_to_matrix(p_quat)
        valid_mask[i] = True

    # Differentiate contiguous valid segments independently so gaps never create spikes
    idx = 0
    while idx < n:
        if not valid_mask[idx]:
            idx += 1
            continue
        end = idx
        while end < n and valid_mask[end]:
            end += 1
        if end - idx >= 2:
            t_seg = t_tel_sec[idx:end]
            pos_seg = _zero_phase_smooth(pelvis_pos[idx:end], t_seg, smooth_window_s)
            vel_world = _finite_diff_time(pos_seg, t_seg)
            vel_body = np.einsum("nji,nj->ni", rot_mats[idx:end], vel_world)
            ang_body = _body_ang_vel_from_matrices(rot_mats[idx:end], t_seg)
            if smooth_window_s > 0.0:
                ang_body = _zero_phase_smooth(ang_body, t_seg, smooth_window_s)
            lin_vel_body[idx:end] = vel_body
            ang_vel_body[idx:end] = ang_body
        idx = end

    return {
        "pelvis_pos": pelvis_pos,
        "pelvis_quat": pelvis_quat,
        "lin_vel_body": lin_vel_body,
        "ang_vel_body": ang_vel_body,
        "valid": valid_mask,
        "age_ms": age_ms,
    }
