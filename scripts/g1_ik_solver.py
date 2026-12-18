"""
Analytical/Numerical Inverse Kinematics solver for G1 6-DOF legs.
Uses exact forward kinematics from MJCF and numerical IK for accuracy.

Coordinate frames:
- MediaPipe world (mirrored): +X right, +Y down, -Z forward
- G1 robot (from MJCF): +X forward, +Y left, +Z up
"""

import numpy as np
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass

from g1_common import (
    RIGHT_LEG_JOINTS,
    LEFT_LEG_JOINTS,
    LEG_HIP_PITCH_LIMIT,
    LEG_HIP_ROLL_LIMIT,
    LEG_KNEE_LIMIT,
    LEG_NEUTRAL_HIP_PITCH,
    LEG_NEUTRAL_HIP_ROLL,
    LEG_NEUTRAL_HIP_YAW,
    LEG_NEUTRAL_KNEE,
    LEG_NEUTRAL_ANKLE_PITCH,
    LEG_NEUTRAL_ANKLE_ROLL,
)


# ===================== LEG GEOMETRY (from g1_23dof.xml zero-pose FK) =====================

# Joint positions in robot frame (pelvis at origin) when all joints = 0
L_HIP_PITCH_POS = np.array([0.0, 0.064452, -0.1027])
L_HIP_ROLL_POS = np.array([0.0, 0.116452, -0.133165])
L_HIP_YAW_POS = np.array([0.025001, 0.116452, -0.257285])
L_KNEE_POS = np.array([-0.053272, 0.118601, -0.434625])
L_ANKLE_PITCH_POS = np.array([-0.053272, 0.118601, -0.734635])
L_ANKLE_ROLL_POS = np.array([-0.053272, 0.118601, -0.752193])

R_HIP_PITCH_POS = np.array([0.0, -0.064452, -0.1027])
R_HIP_ROLL_POS = np.array([0.0, -0.116452, -0.133165])
R_HIP_YAW_POS = np.array([0.025001, -0.116452, -0.257285])
R_KNEE_POS = np.array([-0.053272, -0.118601, -0.434625])
R_ANKLE_PITCH_POS = np.array([-0.053272, -0.118601, -0.734635])
R_ANKLE_ROLL_POS = np.array([-0.053272, -0.118601, -0.752193])

# Link vectors in zero configuration (from parent joint to child joint)
L_V_HIP_PITCH_TO_ROLL = L_HIP_ROLL_POS - L_HIP_PITCH_POS       # [0, 0.052, -0.030465]
L_V_HIP_ROLL_TO_YAW = L_HIP_YAW_POS - L_HIP_ROLL_POS           # [0.025001, 0, -0.12412]
L_V_HIP_YAW_TO_KNEE = L_KNEE_POS - L_HIP_YAW_POS               # [-0.078273, 0.0021489, -0.17734]
L_V_KNEE_TO_ANKLE_PITCH = L_ANKLE_PITCH_POS - L_KNEE_POS       # [0, 0, -0.30001]
L_V_ANKLE_PITCH_TO_ROLL = L_ANKLE_ROLL_POS - L_ANKLE_PITCH_POS # [0, 0, -0.017558]

R_V_HIP_PITCH_TO_ROLL = R_HIP_ROLL_POS - R_HIP_PITCH_POS       # [0, -0.052, -0.030465]
R_V_HIP_ROLL_TO_YAW = R_HIP_YAW_POS - R_HIP_ROLL_POS           # [0.025001, 0, -0.12412]
R_V_HIP_YAW_TO_KNEE = R_KNEE_POS - R_HIP_YAW_POS               # [-0.078273, -0.0021489, -0.17734]
R_V_KNEE_TO_ANKLE_PITCH = R_ANKLE_PITCH_POS - R_KNEE_POS       # [0, 0, -0.30001]
R_V_ANKLE_PITCH_TO_ROLL = R_ANKLE_ROLL_POS - R_ANKLE_PITCH_POS # [0, 0, -0.017558]

# Neutral foot positions (ankle_roll joint at zero pose)
NEUTRAL_FOOT_LEFT = L_ANKLE_ROLL_POS.copy()
NEUTRAL_FOOT_RIGHT = R_ANKLE_ROLL_POS.copy()

# Hip pitch joint positions (fixed relative to pelvis)
HIP_PITCH_POS_LEFT = L_HIP_PITCH_POS.copy()
HIP_PITCH_POS_RIGHT = R_HIP_PITCH_POS.copy()

# Effective link lengths
HIP_TO_KNEE_LEN = float(np.linalg.norm(L_KNEE_POS - L_HIP_PITCH_POS))      # ~0.341m
KNEE_TO_ANKLE_LEN = float(np.linalg.norm(L_ANKLE_ROLL_POS - L_KNEE_POS))   # ~0.318m
MIN_LEG_SEGMENT_LEN = 0.05
MAX_LEG_SEGMENT_LEN = 1.50


@dataclass
class LegProportions:
    """Estimated leg proportions from calibration."""
    hip_to_knee: float      # distance from hip_pitch joint to knee joint
    knee_to_ankle: float    # distance from knee joint to ankle_roll joint
    hip_offset_y: float     # lateral hip offset from pelvis center
    hip_offset_z: float     # vertical hip offset from pelvis

    @property
    def total_leg_length(self) -> float:
        return self.hip_to_knee + self.knee_to_ankle

    @classmethod
    def from_defaults(cls, side: str = "right") -> "LegProportions":
        if side == "right":
            return cls(
                hip_to_knee=HIP_TO_KNEE_LEN,
                knee_to_ankle=KNEE_TO_ANKLE_LEN,
                hip_offset_y=abs(R_HIP_PITCH_POS[1]),
                hip_offset_z=R_HIP_PITCH_POS[2],
            )
        else:
            return cls(
                hip_to_knee=HIP_TO_KNEE_LEN,
                knee_to_ankle=KNEE_TO_ANKLE_LEN,
                hip_offset_y=abs(L_HIP_PITCH_POS[1]),
                hip_offset_z=L_HIP_PITCH_POS[2],
            )

    def get_hip_pos(self, side: str) -> np.ndarray:
        if side == "right":
            return R_HIP_PITCH_POS.copy()
        else:
            return L_HIP_PITCH_POS.copy()

    def get_neutral_foot_pos(self, side: str) -> np.ndarray:
        if side == "right":
            return NEUTRAL_FOOT_RIGHT.copy()
        else:
            return NEUTRAL_FOOT_LEFT.copy()


# ===================== COORDINATE FRAME TRANSFORMS =====================

def mediapipe_to_robot_point(mp_point: np.ndarray) -> np.ndarray:
    x_mp, y_mp, z_mp = mp_point
    return np.array([-z_mp, -x_mp, -y_mp], dtype=float)


def mediapipe_to_robot_vector(mp_vec: np.ndarray) -> np.ndarray:
    return mediapipe_to_robot_point(mp_vec)


def robot_to_mediapipe_point(robot_point: np.ndarray) -> np.ndarray:
    x_r, y_r, z_r = robot_point
    return np.array([-y_r, -z_r, -x_r], dtype=float)


def apply_waist_yaw_compensation(point: np.ndarray, waist_yaw: float) -> np.ndarray:
    if abs(waist_yaw) < 1e-6:
        return point
    c, s = np.cos(-waist_yaw), np.sin(-waist_yaw)
    x, y, z = point
    return np.array([c*x - s*y, s*x + c*y, z], dtype=float)


# ===================== FORWARD KINEMATICS (exact MJCF match) =====================

def _get_leg_vectors(side: str):
    """Get link vectors and base position for a leg side."""
    if side == "right":
        return (R_HIP_PITCH_POS, R_V_HIP_PITCH_TO_ROLL, R_V_HIP_ROLL_TO_YAW,
                R_V_HIP_YAW_TO_KNEE, R_V_KNEE_TO_ANKLE_PITCH, R_V_ANKLE_PITCH_TO_ROLL)
    else:
        return (L_HIP_PITCH_POS, L_V_HIP_PITCH_TO_ROLL, L_V_HIP_ROLL_TO_YAW,
                L_V_HIP_YAW_TO_KNEE, L_V_KNEE_TO_ANKLE_PITCH, L_V_ANKLE_PITCH_TO_ROLL)


def forward_kinematics_leg(joint_angles: Dict[str, float], side: str) -> np.ndarray:
    """
    Compute foot (ankle_roll) position from joint angles using exact FK.
    Matches the MJCF model exactly.
    """
    hip_pitch_pos, v_hp_to_hr, v_hr_to_hy, v_hy_to_kn, v_kn_to_ap, v_ap_to_ar = _get_leg_vectors(side)

    if side == "right":
        hp = joint_angles.get("right_hip_pitch_joint", 0.0)
        hr = joint_angles.get("right_hip_roll_joint", 0.0)
        hy = joint_angles.get("right_hip_yaw_joint", 0.0)
        kn = joint_angles.get("right_knee_joint", 0.0)
        ap = joint_angles.get("right_ankle_pitch_joint", 0.0)
        ar = joint_angles.get("right_ankle_roll_joint", 0.0)
    else:
        hp = joint_angles.get("left_hip_pitch_joint", 0.0)
        hr = joint_angles.get("left_hip_roll_joint", 0.0)
        hy = joint_angles.get("left_hip_yaw_joint", 0.0)
        kn = joint_angles.get("left_knee_joint", 0.0)
        ap = joint_angles.get("left_ankle_pitch_joint", 0.0)
        ar = joint_angles.get("left_ankle_roll_joint", 0.0)

    def rot_x(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    def rot_y(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    def rot_z(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    R = np.eye(3)
    pos = hip_pitch_pos.copy()

    # hip_pitch (Y-axis)
    R = R @ rot_y(hp)
    pos = pos + R @ v_hp_to_hr

    # hip_roll (X-axis)
    R = R @ rot_x(hr)
    pos = pos + R @ v_hr_to_hy

    # hip_yaw (Z-axis)
    R = R @ rot_z(hy)
    pos = pos + R @ v_hy_to_kn

    # knee (Y-axis)
    R = R @ rot_y(kn)
    pos = pos + R @ v_kn_to_ap

    # ankle_pitch (Y-axis)
    R = R @ rot_y(ap)
    pos = pos + R @ v_ap_to_ar

    # ankle_roll (X-axis) - no further translation
    R = R @ rot_x(ar)

    return pos


def forward_kinematics_leg_full(joint_angles: Dict[str, float], side: str) -> Dict[str, np.ndarray]:
    """Compute all joint positions for debugging."""
    hip_pitch_pos, v_hp_to_hr, v_hr_to_hy, v_hy_to_kn, v_kn_to_ap, v_ap_to_ar = _get_leg_vectors(side)

    if side == "right":
        hp = joint_angles.get("right_hip_pitch_joint", 0.0)
        hr = joint_angles.get("right_hip_roll_joint", 0.0)
        hy = joint_angles.get("right_hip_yaw_joint", 0.0)
        kn = joint_angles.get("right_knee_joint", 0.0)
        ap = joint_angles.get("right_ankle_pitch_joint", 0.0)
        ar = joint_angles.get("right_ankle_roll_joint", 0.0)
        prefix = "right"
    else:
        hp = joint_angles.get("left_hip_pitch_joint", 0.0)
        hr = joint_angles.get("left_hip_roll_joint", 0.0)
        hy = joint_angles.get("left_hip_yaw_joint", 0.0)
        kn = joint_angles.get("left_knee_joint", 0.0)
        ap = joint_angles.get("left_ankle_pitch_joint", 0.0)
        ar = joint_angles.get("left_ankle_roll_joint", 0.0)
        prefix = "left"

    def rot_x(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    def rot_y(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    def rot_z(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    R = np.eye(3)
    pos = hip_pitch_pos.copy()
    positions = {f"{prefix}_hip_pitch_joint": pos.copy()}

    R = R @ rot_y(hp)
    pos = pos + R @ v_hp_to_hr
    positions[f"{prefix}_hip_roll_joint"] = pos.copy()

    R = R @ rot_x(hr)
    pos = pos + R @ v_hr_to_hy
    positions[f"{prefix}_hip_yaw_joint"] = pos.copy()

    R = R @ rot_z(hy)
    pos = pos + R @ v_hy_to_kn
    positions[f"{prefix}_knee_joint"] = pos.copy()

    R = R @ rot_y(kn)
    pos = pos + R @ v_kn_to_ap
    positions[f"{prefix}_ankle_pitch_joint"] = pos.copy()

    R = R @ rot_y(ap)
    pos = pos + R @ v_ap_to_ar
    positions[f"{prefix}_ankle_roll_joint"] = pos.copy()

    R = R @ rot_x(ar)

    return positions


# ===================== NUMERICAL IK (Jacobian Transpose) =====================

def _validate_proportions(proportions: Optional[LegProportions], side: str) -> LegProportions:
    """Return valid LegProportions, falling back safely to G1 defaults if missing or malformed."""
    defaults = LegProportions.from_defaults(side)
    if proportions is None:
        return defaults
    try:
        htk = float(proportions.hip_to_knee)
        kta = float(proportions.knee_to_ankle)
        hy = float(proportions.hip_offset_y)
        hz = float(proportions.hip_offset_z)
    except (TypeError, ValueError, AttributeError):
        return defaults
    if (not np.isfinite(htk) or not np.isfinite(kta) or not np.isfinite(hy) or not np.isfinite(hz)
            or htk < MIN_LEG_SEGMENT_LEN or htk > MAX_LEG_SEGMENT_LEN
            or kta < MIN_LEG_SEGMENT_LEN or kta > MAX_LEG_SEGMENT_LEN):
        return defaults
    return LegProportions(hip_to_knee=htk, knee_to_ankle=kta, hip_offset_y=abs(hy), hip_offset_z=hz)


def _are_finite_3d(*pts) -> bool:
    for pt in pts:
        if pt is None:
            return False
        arr = np.asarray(pt, dtype=float)
        if arr.shape != (3,) or not np.all(np.isfinite(arr)):
            return False
    return True


def solve_leg_ik_numerical(
    target_foot_pos: np.ndarray,
    target_knee_pos: Optional[np.ndarray] = None,
    proportions: LegProportions = None,
    side: str = "right",
    initial_guess: Optional[Dict[str, float]] = None,
    max_iterations: int = 60,
    tolerance: float = 1e-4,
    hip_pitch_limit: float = LEG_HIP_PITCH_LIMIT,
    hip_roll_limit: float = LEG_HIP_ROLL_LIMIT,
    knee_limit: float = LEG_KNEE_LIMIT,
) -> Dict[str, float]:
    """
    Solve 6-DOF leg IK using Damped Least Squares (Levenberg-Marquardt) over exact MJCF FK.
    Robust near neutral (knee=0), handles unreachable targets smoothly, and enforces joint limits.
    """
    joint_names = RIGHT_LEG_JOINTS if side == "right" else LEFT_LEG_JOINTS

    neutral_q = np.array([
        LEG_NEUTRAL_HIP_PITCH, LEG_NEUTRAL_HIP_ROLL, LEG_NEUTRAL_HIP_YAW,
        LEG_NEUTRAL_KNEE, LEG_NEUTRAL_ANKLE_PITCH, LEG_NEUTRAL_ANKLE_ROLL,
    ], dtype=float)

    # Joint limits (match runtime tracking limits + MJCF safety)
    q_min = np.array([-hip_pitch_limit, -hip_roll_limit, -0.5, 0.0, -0.5, -0.2], dtype=float)
    q_max = np.array([hip_pitch_limit, hip_roll_limit, 0.5, knee_limit, 0.5, 0.2], dtype=float)

    if initial_guess is None:
        q = neutral_q.copy()
    else:
        q_list = []
        for i, n in enumerate(joint_names):
            v = initial_guess.get(n, neutral_q[i])
            q_list.append(float(v) if (v is not None and np.isfinite(v)) else neutral_q[i])
        q = np.clip(np.array(q_list, dtype=float), q_min, q_max)

    if not _are_finite_3d(target_foot_pos):
        return {joint_names[i]: float(q[i]) for i in range(6)}

    target_foot = np.asarray(target_foot_pos, dtype=float)
    use_knee_hint = _are_finite_3d(target_knee_pos)
    target_knee = np.asarray(target_knee_pos, dtype=float) if use_knee_hint else None

    # Task & nullspace regularization parameters
    knee_weight = 0.25 if use_knee_hint else 0.0
    damping = 0.05
    # Higher nullspace stiffness on poorly-observable DOFs (hip_yaw, ankle_pitch, ankle_roll)
    # and zero drag on primary tracking DOFs (hip_pitch, hip_roll, knee)
    posture_gain = np.array([0.0, 0.0, 0.15, 0.0, 0.20, 0.35], dtype=float)
    eps = 1e-6
    foot_key = f"{side}_ankle_roll_joint"
    knee_key = f"{side}_knee_joint"

    def _run_dls(q_start):
        q_cur = np.clip(q_start.copy(), q_min, q_max)
        for _ in range(max_iterations):
            current_angles = {joint_names[i]: q_cur[i] for i in range(6)}
            current_full = forward_kinematics_leg_full(current_angles, side)
            current_foot = current_full[foot_key]
            pos_error = target_foot - current_foot

            if float(np.linalg.norm(pos_error)) < tolerance:
                if not use_knee_hint or float(np.linalg.norm(target_knee - current_full[knee_key])) < 0.02:
                    break

            if use_knee_hint:
                knee_error = target_knee - current_full[knee_key]
                e_vec = np.concatenate([pos_error, knee_weight * knee_error])
                J = np.zeros((6, 6), dtype=float)
                current_knee = current_full[knee_key]
                for i in range(6):
                    q_plus = q_cur.copy()
                    q_plus[i] += eps
                    angles_plus = {joint_names[j]: q_plus[j] for j in range(6)}
                    plus_full = forward_kinematics_leg_full(angles_plus, side)
                    J[0:3, i] = (plus_full[foot_key] - current_foot) / eps
                    J[3:6, i] = knee_weight * (plus_full[knee_key] - current_knee) / eps
            else:
                e_vec = pos_error
                J = np.zeros((3, 6), dtype=float)
                for i in range(6):
                    q_plus = q_cur.copy()
                    q_plus[i] += eps
                    angles_plus = {joint_names[j]: q_plus[j] for j in range(6)}
                    foot_plus = forward_kinematics_leg(angles_plus, side)
                    J[:, i] = (foot_plus - current_foot) / eps

            A = J.T @ J + (damping ** 2) * np.eye(6) + np.diag(posture_gain)
            b = J.T @ e_vec - posture_gain * (q_cur - neutral_q)
            dq = np.linalg.solve(A, b)

            max_step = 0.25
            dq_norm = float(np.linalg.norm(dq))
            if dq_norm > max_step:
                dq = dq * (max_step / dq_norm)

            q_new = np.clip(q_cur + dq, q_min, q_max)
            if float(np.linalg.norm(q_new - q_cur)) < 1e-6:
                q_cur = q_new
                break
            q_cur = q_new

        final_angles = {joint_names[i]: float(q_cur[i]) for i in range(6)}
        final_err = float(np.linalg.norm(target_foot - forward_kinematics_leg(final_angles, side)))
        return q_cur, final_err

    q_best, best_err = _run_dls(q)

    # Escape straight-leg singularity (knee == 0) when target lies closer to hip than full reach
    if best_err > 0.015:
        q_flex = np.array([-0.45, 0.0, 0.0, 0.85, 0.0, 0.0], dtype=float)
        q_cand, cand_err = _run_dls(q_flex)
        if cand_err + 1e-4 < best_err:
            q_best, best_err = q_cand, cand_err

    q_best = np.clip(q_best, q_min, q_max)
    return {joint_names[i]: float(q_best[i]) for i in range(6)}


# ===================== HIGH-LEVEL IK INTERFACE =====================

class LegIKSolver:
    """
    High-level IK solver for G1 legs with calibration, smoothing, and safety.
    Uses numerical IK with exact FK for accuracy.
    """

    def __init__(
        self,
        side: str,
        proportions: LegProportions = None,
        hip_pitch_limit: float = LEG_HIP_PITCH_LIMIT,
        hip_roll_limit: float = LEG_HIP_ROLL_LIMIT,
        knee_limit: float = LEG_KNEE_LIMIT,
    ):
        self.side = side
        self.proportions = _validate_proportions(proportions, side)
        self.hip_pitch_limit = hip_pitch_limit
        self.hip_roll_limit = hip_roll_limit
        self.knee_limit = knee_limit

        # State for smoothing
        self.smoothed_angles = None
        self.prev_angles = None
        self.ema_alpha = 0.2
        self.max_speed = 3.0  # rad/s

        # Neutral pose
        self.neutral_angles = {
            f"{side}_hip_pitch_joint": LEG_NEUTRAL_HIP_PITCH,
            f"{side}_hip_roll_joint": LEG_NEUTRAL_HIP_ROLL,
            f"{side}_hip_yaw_joint": LEG_NEUTRAL_HIP_YAW,
            f"{side}_knee_joint": LEG_NEUTRAL_KNEE,
            f"{side}_ankle_pitch_joint": LEG_NEUTRAL_ANKLE_PITCH,
            f"{side}_ankle_roll_joint": LEG_NEUTRAL_ANKLE_ROLL,
        }
        self.smoothed_angles = dict(self.neutral_angles)
        self.last_raw_angles = dict(self.neutral_angles)

    def update_proportions(self, proportions: Optional[LegProportions], preserve_state: bool = True):
        """Update calibrated leg proportions safely without resetting smoothed pose."""
        self.proportions = _validate_proportions(proportions, self.side)
        if not preserve_state:
            self.reset()

    def _map_landmarks_to_robot_targets(
        self,
        hip_pos_mp: np.ndarray,
        knee_pos_mp: np.ndarray,
        ankle_pos_mp: np.ndarray,
        waist_yaw: float = 0.0,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Scale human hip->knee->ankle vectors from calibrated human proportions into G1 leg frame."""
        if not _are_finite_3d(hip_pos_mp, knee_pos_mp, ankle_pos_mp):
            return None

        wy = float(waist_yaw) if (waist_yaw is not None and np.isfinite(waist_yaw)) else 0.0
        hip_r = apply_waist_yaw_compensation(mediapipe_to_robot_point(hip_pos_mp), wy)
        knee_r = apply_waist_yaw_compensation(mediapipe_to_robot_point(knee_pos_mp), wy)
        ankle_r = apply_waist_yaw_compensation(mediapipe_to_robot_point(ankle_pos_mp), wy)

        v_thigh_human = knee_r - hip_r
        v_shank_human = ankle_r - knee_r
        if float(np.linalg.norm(v_thigh_human)) < 1e-4 or float(np.linalg.norm(v_shank_human)) < 1e-4:
            return None

        props = _validate_proportions(self.proportions, self.side)
        thigh_scale = HIP_TO_KNEE_LEN / props.hip_to_knee
        shank_scale = KNEE_TO_ANKLE_LEN / props.knee_to_ankle

        g1_hip = self.proportions.get_hip_pos(self.side)
        target_knee = g1_hip + v_thigh_human * thigh_scale
        target_foot = target_knee + v_shank_human * shank_scale
        return target_foot, target_knee

    def compute_targets(
        self,
        hip_pos_mp: np.ndarray,
        knee_pos_mp: np.ndarray,
        ankle_pos_mp: np.ndarray,
        waist_yaw: float = 0.0,
        dt: float = 1/30,
        apply_smoothing: bool = True,
    ) -> Dict[str, float]:
        """
        Compute IK targets from MediaPipe landmarks scaled by calibrated LegProportions.
        """
        mapped_targets = self._map_landmarks_to_robot_targets(
            hip_pos_mp, knee_pos_mp, ankle_pos_mp, waist_yaw=waist_yaw
        )
        if mapped_targets is None:
            return dict(self.smoothed_angles)

        target_foot, target_knee = mapped_targets
        initial_guess = self.smoothed_angles.copy() if self.smoothed_angles else None

        raw_angles = solve_leg_ik_numerical(
            target_foot_pos=target_foot,
            target_knee_pos=target_knee,
            proportions=self.proportions,
            side=self.side,
            initial_guess=initial_guess,
            hip_pitch_limit=self.hip_pitch_limit,
            hip_roll_limit=self.hip_roll_limit,
            knee_limit=self.knee_limit,
        )
        self.last_raw_angles = dict(raw_angles)

        if not apply_smoothing:
            # Update warm-start seed while leaving outer tracker to handle EMA/ramp/rate limiting
            self.smoothed_angles = self._clamp_only(raw_angles)
            return dict(self.smoothed_angles)

        return self._smooth_and_limit(raw_angles, dt)

    def _clamp_only(self, raw_angles: Dict[str, float]) -> Dict[str, float]:
        joint_names = RIGHT_LEG_JOINTS if self.side == "right" else LEFT_LEG_JOINTS
        clamped = {}
        for name in joint_names:
            val = float(raw_angles.get(name, self.neutral_angles[name]))
            if not np.isfinite(val):
                val = self.neutral_angles[name]
            if "hip_pitch" in name:
                val = float(np.clip(val, -self.hip_pitch_limit, self.hip_pitch_limit))
            elif "hip_roll" in name:
                val = float(np.clip(val, -self.hip_roll_limit, self.hip_roll_limit))
            elif "knee" in name:
                val = float(np.clip(val, 0.0, self.knee_limit))
            clamped[name] = val
        return clamped

    def _smooth_and_limit(self, raw_angles: Dict[str, float], dt: float) -> Dict[str, float]:
        """Apply EMA smoothing and rate limiting."""
        joint_names = RIGHT_LEG_JOINTS if self.side == "right" else LEFT_LEG_JOINTS
        smoothed = {}

        max_delta = self.max_speed * dt

        for name in joint_names:
            target = raw_angles.get(name, self.neutral_angles[name])
            prev = self.smoothed_angles.get(name, self.neutral_angles[name])

            # EMA smoothing
            candidate = self.ema_alpha * target + (1.0 - self.ema_alpha) * prev

            # Rate limiting
            delta = candidate - prev
            if abs(delta) > max_delta:
                candidate = prev + np.sign(delta) * max_delta

            # Clamp to limits
            if "hip_pitch" in name:
                candidate = float(np.clip(candidate, -self.hip_pitch_limit, self.hip_pitch_limit))
            elif "hip_roll" in name:
                candidate = float(np.clip(candidate, -self.hip_roll_limit, self.hip_roll_limit))
            elif "knee" in name:
                candidate = float(np.clip(candidate, 0.0, self.knee_limit))

            smoothed[name] = candidate

        self.smoothed_angles = smoothed
        return smoothed

    def reset(self):
        """Reset to neutral pose."""
        self.smoothed_angles = dict(self.neutral_angles)
        self.prev_angles = None


# ===================== CALIBRATION =====================

def estimate_leg_proportions_from_landmarks(
    hip_mp: np.ndarray,
    knee_mp: np.ndarray,
    ankle_mp: np.ndarray,
    waist_yaw: float = 0.0,
    side: str = "right",
) -> LegProportions:
    """
    Estimate leg proportions from a neutral standing pose calibration.
    Raises ValueError if landmarks are invalid/non-finite or segments are unrealistically short/long.
    """
    if not _are_finite_3d(hip_mp, knee_mp, ankle_mp):
        raise ValueError(f"Non-finite or malformed landmarks for {side} leg calibration")

    wy = float(waist_yaw) if (waist_yaw is not None and np.isfinite(waist_yaw)) else 0.0
    hip_r = apply_waist_yaw_compensation(mediapipe_to_robot_point(hip_mp), wy)
    knee_r = apply_waist_yaw_compensation(mediapipe_to_robot_point(knee_mp), wy)
    ankle_r = apply_waist_yaw_compensation(mediapipe_to_robot_point(ankle_mp), wy)

    thigh_len = float(np.linalg.norm(knee_r - hip_r))
    shank_len = float(np.linalg.norm(ankle_r - knee_r))
    if (thigh_len < MIN_LEG_SEGMENT_LEN or thigh_len > MAX_LEG_SEGMENT_LEN
            or shank_len < MIN_LEG_SEGMENT_LEN or shank_len > MAX_LEG_SEGMENT_LEN):
        raise ValueError(
            f"Unrealistic {side} leg calibration lengths: thigh={thigh_len:.3f}m, shank={shank_len:.3f}m"
        )

    hip_offset_y = float(abs(hip_r[1]))
    hip_offset_z = float(hip_r[2])

    return LegProportions(
        hip_to_knee=thigh_len,
        knee_to_ankle=shank_len,
        hip_offset_y=hip_offset_y,
        hip_offset_z=hip_offset_z,
    )


def compute_ik_leg_targets(
    landmarks,
    side: str,
    waist_yaw: float = 0.0,
    proportions: LegProportions = None,
    ik_solver: "LegIKSolver" = None,
) -> Tuple[Dict[str, float], Optional["LegIKSolver"]]:
    """
    Compute IK-based leg joint targets from MediaPipe landmarks.
    """
    if side == "right":
        hip_idx, knee_idx, ankle_idx = 23, 25, 27
    else:
        hip_idx, knee_idx, ankle_idx = 24, 26, 28

    def get_lm(idx):
        lm = landmarks[idx]
        return np.array([lm.x, lm.y, lm.z], dtype=float)

    hip_mp = get_lm(hip_idx)
    knee_mp = get_lm(knee_idx)
    ankle_mp = get_lm(ankle_idx)

    if ik_solver is None:
        ik_solver = LegIKSolver(side, proportions)

    targets = ik_solver.compute_targets(hip_mp, knee_mp, ankle_mp, waist_yaw)

    return targets, ik_solver


# ===================== UTILITIES =====================

def get_ik_joint_names(side: str) -> List[str]:
    return RIGHT_LEG_JOINTS if side == "right" else LEFT_LEG_JOINTS


def get_direct_joint_names(side: str) -> List[str]:
    return RIGHT_LEG_JOINTS if side == "right" else LEFT_LEG_JOINTS


# ===================== TESTING =====================

if __name__ == "__main__":
    print("Testing G1 Leg IK Solver (Numerical)...")

    # Test 1: Neutral standing pose - should give all zeros
    print("\n=== Test 1: Neutral Standing (FK at zero) ===")
    proportions = LegProportions.from_defaults("right")
    print(f"Default proportions: hip_to_knee={proportions.hip_to_knee:.3f}, knee_to_ankle={proportions.knee_to_ankle:.3f}")

    neutral_foot = proportions.get_neutral_foot_pos("right")
    print(f"Neutral foot pos (FK zero): {neutral_foot}")

    targets = solve_leg_ik_numerical(
        target_foot_pos=neutral_foot,
        side="right",
    )
    print(f"Right leg IK at neutral: {targets}")
    for k, v in targets.items():
        print(f"  {k}: {np.degrees(v):.2f} deg")

    # Verify with FK
    fk_pos = forward_kinematics_leg(targets, "right")
    print(f"FK verification: {fk_pos}")
    print(f"Error: {np.linalg.norm(fk_pos - neutral_foot):.6f}m")

    # Left leg
    neutral_foot_left = proportions.get_neutral_foot_pos("left")
    targets_left = solve_leg_ik_numerical(
        target_foot_pos=neutral_foot_left,
        side="left",
    )
    print(f"\nLeft leg IK at neutral: {targets_left}")
    fk_pos_left = forward_kinematics_leg(targets_left, "left")
    print(f"FK verification: {fk_pos_left}")
    print(f"Error: {np.linalg.norm(fk_pos_left - neutral_foot_left):.6f}m")

    # Test 2: Knee bend (squat - pelvis lowers so foot rises +0.18m relative to pelvis)
    print("\n=== Test 2: Knee Bend (Squat) ===")
    foot_squat = neutral_foot + np.array([0.0, 0.0, 0.18])
    print(f"Foot target (relative lift for fixed pelvis squat): {foot_squat}")

    targets_squat = solve_leg_ik_numerical(
        target_foot_pos=foot_squat,
        side="right",
    )
    print(f"Squat targets: {targets_squat}")
    print(f"  Hip pitch: {np.degrees(targets_squat['right_hip_pitch_joint']):.1f} deg")
    print(f"  Knee: {np.degrees(targets_squat['right_knee_joint']):.1f} deg")

    fk_squat = forward_kinematics_leg(targets_squat, "right")
    print(f"FK: {fk_squat}, target: {foot_squat}, error: {np.linalg.norm(fk_squat - foot_squat):.6f}m")

    # Test 3: Leg raise forward (reachable within +-1.0 rad hip pitch limit)
    print("\n=== Test 3: Leg Raise Forward ===")
    foot_forward = R_HIP_PITCH_POS + np.array([0.25, -0.054, -0.52])
    targets_raise = solve_leg_ik_numerical(
        target_foot_pos=foot_forward,
        side="right",
    )
    print(f"Leg raise targets: {targets_raise}")
    print(f"  Hip pitch: {np.degrees(targets_raise['right_hip_pitch_joint']):.1f} deg")
    print(f"  Knee: {np.degrees(targets_raise['right_knee_joint']):.1f} deg")
    print(f"  Hip yaw: {np.degrees(targets_raise['right_hip_yaw_joint']):.1f} deg")

    fk_raise = forward_kinematics_leg(targets_raise, "right")
    print(f"FK: {fk_raise}, target: {foot_forward}, error: {np.linalg.norm(fk_raise - foot_forward):.6f}m")

    # Test 4: Leg abduct (side)
    print("\n=== Test 4: Leg Abduct Side ===")
    foot_side = R_HIP_PITCH_POS + np.array([0.0, -0.25, -0.65])
    targets_side = solve_leg_ik_numerical(
        target_foot_pos=foot_side,
        side="right",
    )
    print(f"Leg side targets: {targets_side}")
    print(f"  Hip roll: {np.degrees(targets_side['right_hip_roll_joint']):.1f} deg")
    print(f"  Hip yaw: {np.degrees(targets_side['right_hip_yaw_joint']):.1f} deg")
    print(f"  Knee: {np.degrees(targets_side['right_knee_joint']):.1f} deg")

    fk_side = forward_kinematics_leg(targets_side, "right")
    print(f"FK: {fk_side}, target: {foot_side}, error: {np.linalg.norm(fk_side - foot_side):.6f}m")

    # Test 5: Left leg mirror (reachable within +-1.0 rad hip pitch limit)
    print("\n=== Test 5: Left Leg Mirror ===")
    foot_left_raise = L_HIP_PITCH_POS + np.array([0.25, 0.054, -0.52])
    targets_left_raise = solve_leg_ik_numerical(
        target_foot_pos=foot_left_raise,
        side="left",
    )
    print(f"Left leg raise: {targets_left_raise}")
    print(f"  Hip pitch: {np.degrees(targets_left_raise['left_hip_pitch_joint']):.1f} deg")
    print(f"  Hip roll: {np.degrees(targets_left_raise['left_hip_roll_joint']):.1f} deg")
    print(f"  Hip yaw: {np.degrees(targets_left_raise['left_hip_yaw_joint']):.1f} deg")

    fk_left = forward_kinematics_leg(targets_left_raise, "left")
    print(f"FK: {fk_left}, target: {foot_left_raise}, error: {np.linalg.norm(fk_left - foot_left_raise):.6f}m")

    # Test 6: LegIKSolver class
    print("\n=== Test 6: LegIKSolver Class ===")
    solver = LegIKSolver("right", proportions)

    def robot_to_mp(robot_pt):
        x, y, z = robot_pt
        return np.array([-y, -z, -x])

    neutral_hip_mp = robot_to_mp(R_HIP_PITCH_POS)
    neutral_knee_mp = robot_to_mp(R_KNEE_POS)
    neutral_ankle_mp = robot_to_mp(R_ANKLE_ROLL_POS)

    print(f"MP hip: {neutral_hip_mp}")
    print(f"MP knee: {neutral_knee_mp}")
    print(f"MP ankle: {neutral_ankle_mp}")

    targets_solver = solver.compute_targets(neutral_hip_mp, neutral_knee_mp, neutral_ankle_mp, 0.0)
    print(f"Solver targets: {targets_solver}")

    # Test 7: Speed test
    print("\n=== Test 7: Speed Test ===")
    import time
    start = time.time()
    for _ in range(100):
        solve_leg_ik_numerical(target_foot_pos=neutral_foot, side="right")
    elapsed = time.time() - start
    print(f"100 IK solves in {elapsed*1000:.1f}ms ({elapsed/100*1000:.2f}ms per solve)")

    print("\n=== All Tests Complete ===")