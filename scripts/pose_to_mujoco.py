"""
Live webcam pose tracking -> MuJoCo Unitree G1 BOTH arms control (Part 2 - Bilateral Hand Tracking).
- Fixed-base standing G1 with active stabilization on legs, waist
- Uses MediaPipe pose_world_landmarks for 3D joint mapping, pose_landmarks for display
- MediaPipe Hand Landmarker for bilateral hand closedness -> Dex1 gripper control
- Neutral pose calibration saved to config/neutral_pose.json
- Hand calibration saved to config/hand_calibration.json
- FPS overlay, TRACKING LOST freeze + smooth resume (per arm), and CSV session recording
"""
import argparse
import csv
import os
import queue
import sys
import threading
import time
from datetime import datetime

import cv2
import mediapipe as mp
import mujoco
import mujoco.viewer
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import (
    HandLandmarkerOptions,
    HandLandmarksConnections,
    PoseLandmarksConnections,
    drawing_utils,
)

# MediaPipe Hand Landmark indices
HAND_WRIST = 0
HAND_CONNECTIONS = HandLandmarksConnections.HAND_CONNECTIONS

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from g1_common import (  # noqa: E402
    DEFAULT_RIGHT_ARM_HANGING,
    DEFAULT_LEFT_ARM_HANGING,
    RECORDINGS_DIR,
    RIGHT_ARM_JOINTS,
    LEFT_ARM_JOINTS,
    RIGHT_LEG_JOINTS,
    LEFT_LEG_JOINTS,
    ALL_LEG_JOINTS,
    RIGHT_GRIPPER_JOINTS,
    LEFT_GRIPPER_JOINTS,
    RIGHT_ELBOW,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    LEFT_ELBOW,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_ANKLE,
    G1RobotController,
    LEG_VALID_FRAMES,
    check_bilateral_landmark_visibility,
    check_bilateral_leg_landmark_visibility,
    diagnose_bilateral_leg_tracking,
    legs_inside_frame,
    compute_calibration_offsets,
    compute_raw_arm_angles,
    compute_raw_left_arm_angles,
    compute_raw_leg_angles,
    ensure_pose_landmarker_model,
    ensure_hand_landmarker_model,
    get_landmark_3d,
    load_calibration,
    load_hand_calibration,
    load_waist_calibration,
    load_leg_calibration,
    load_ik_leg_calibration,
    save_ik_leg_calibration,
    compute_ik_leg_calibration_offsets,
    map_pose_to_joints,
    map_legs_to_joints,
    map_legs_to_joints_ik,
    save_calibration,
    save_hand_calibration,
    save_waist_calibration,
    save_leg_calibration,
    calculate_hand_closedness,
    map_closedness_to_gripper,
    DEFAULT_HAND_CALIBRATION,
    DEFAULT_WAIST_CALIBRATION,
    DEFAULT_LEG_CALIBRATION,
    WAIST_CALIBRATION_FILE,
    LEG_CALIBRATION_FILE,
    IK_LEG_CALIBRATION_FILE,
    GRIPPER_OPEN_POS,
    GRIPPER_CLOSED_POS,
    WaistTracker,
    LegTracker,
    BilateralLegTracker,
    compute_waist_yaw_from_landmarks,
    WAIST_YAW_JOINT,
    DEFAULT_POSE_MODEL_VARIANT,
    get_pose_model_config,
    OneEuroFilter,
    LandmarkOneEuroFilter,
    LANDMARK_ONE_EURO_MIN_CUTOFF,
    LANDMARK_ONE_EURO_BETA,
    LANDMARK_ONE_EURO_D_CUTOFF,
    ARM_ONE_EURO_MIN_CUTOFF,
    ARM_ONE_EURO_BETA,
    ARM_ONE_EURO_D_CUTOFF,
    LEG_RETURN_DELAY_SEC,
    LEG_RETURN_SPEED,
    get_ik_leg_proportions,
)

# ===================== IK LEG TRACKER =====================
class IKLegTracker:
    """
    IK-based leg tracker using numerical inverse kinematics.

    Uses MediaPipe hip/knee/ankle world landmarks to compute target foot/knee
    positions, then solves for 6-DOF G1 leg joint angles using Jacobian transpose
    optimization. Provides EMA smoothing, rate limiting, deadband, and hold-on-loss
    with smooth resume - matching the LegTracker interface.

    Tracks all 6 joints per leg: hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll.
    """

    def __init__(self, label, joint_ranges, ik_solver=None,
                 min_cutoff=1.0, beta=0.0, d_cutoff=1.0,
                 max_speed=2.0, deadband=0.02):
        self.label = label  # "Right" or "Left"
        self.joint_ranges = joint_ranges
        self.is_right = (label.lower() == "right")

        # All 6 leg joints (IK tracks all, not just 3)
        self.all_joints = [
            f"{label.lower()}_hip_pitch_joint",
            f"{label.lower()}_hip_roll_joint",
            f"{label.lower()}_hip_yaw_joint",
            f"{label.lower()}_knee_joint",
            f"{label.lower()}_ankle_pitch_joint",
            f"{label.lower()}_ankle_roll_joint",
        ]

        # Deadband per joint
        self.deadband = {j: float(deadband) for j in self.all_joints}

        # Rate limiting (max angular speed rad/s)
        self.max_speed = float(max_speed)

        # IK solver (will be created on first valid frame if not provided)
        self.ik_solver = ik_solver

        # State
        self.smoothed = {j: 0.0 for j in self.all_joints}
        self.last_raw = {j: 0.0 for j in self.all_joints}
        self.last_valid_time = 0.0
        self.prev_time = 0.0
        self.tracking_active = False
        self.was_tracking_lost = True
        self.resume_counter = 0
        self.valid_streak = 0
        self._last_call_time = 0.0
        self._last_landmarks = None  # (hip_mp, knee_mp, ankle_mp)
        self._last_waist_yaw = 0.0

    def update(self, valid, mapped_targets, raw_angles, now, waist_yaw=0.0):
        """
        Update IK leg tracker.

        Args:
            valid: Boolean, True if leg landmarks are valid
            mapped_targets: Dict of IK-computed, limit-clamped targets for this leg
            raw_angles: Dict of raw angles (for CSV logging - can be empty for IK mode)
            now: Current time (time.perf_counter())
            waist_yaw: Current torso yaw for coordinate compensation
        """
        call_dt = (now - self._last_call_time) if (self._last_call_time > 0.0 and now > self._last_call_time) else (1.0 / 30.0)
        call_dt = float(min(call_dt, 0.25))
        self._last_call_time = now

        # Debounce: an inactive/lost leg must be valid for LEG_VALID_FRAMES frames in a row
        has_sample = bool(valid and mapped_targets is not None)
        if has_sample:
            self.valid_streak += 1
        else:
            self.valid_streak = 0
        debounced_valid = has_sample and (self.tracking_active or self.valid_streak >= LEG_VALID_FRAMES)

        if debounced_valid:
            dt = (now - self.prev_time) if (self.prev_time > 0.0 and now > self.prev_time) else (1.0 / 30.0)
            dt = float(min(dt, 0.25))
            self.prev_time = now
            self.last_valid_time = now

            if raw_angles:
                for j in self.all_joints:
                    if j in raw_angles and np.isfinite(raw_angles[j]):
                        self.last_raw[j] = float(raw_angles[j])

            if self.was_tracking_lost:
                self.was_tracking_lost = False
                self.resume_counter = 0
                print(f"\n[TRACKING] {self.label} leg (IK) resumed smoothly.")
            self.tracking_active = True

            # Ramp up smoothing for smooth resume
            if self.resume_counter < RESUME_RAMP_FRAMES:
                self.resume_counter += 1
                eff_alpha = BASE_SMOOTHING_ALPHA * (self.resume_counter / RESUME_RAMP_FRAMES)
            else:
                eff_alpha = 0.3  # Default EMA alpha for IK

            max_delta = self.max_speed * dt
            for name in self.all_joints:
                target = mapped_targets.get(name, self.smoothed[name])

                # Apply deadband
                if abs(target) < self.deadband[name]:
                    target = 0.0

                # EMA smoothing then enforce angular speed limit
                candidate = eff_alpha * target + (1.0 - eff_alpha) * self.smoothed[name]
                delta = candidate - self.smoothed[name]
                if abs(delta) > max_delta:
                    candidate = self.smoothed[name] + np.sign(delta) * max_delta

                # Clamp to joint limits
                if name in self.joint_ranges:
                    low, high = self.joint_ranges[name]
                    candidate = float(np.clip(candidate, low, high))
                self.smoothed[name] = float(candidate)

        else:
            # Hold last valid target; transition to TRACKING LOST and ease back to standing after delay
            self.check_timeout(now, timeout_sec=0.5)
            self._return_to_standing_if_lost(now, call_dt)

    def _return_to_standing_if_lost(self, now, dt):
        """After prolonged loss (> LEG_RETURN_DELAY_SEC), ease active leg back to standing neutral."""
        if self.tracking_active or self.last_valid_time <= 0.0:
            return
        if now - self.last_valid_time <= LEG_RETURN_DELAY_SEC:
            return
        step = LEG_RETURN_SPEED * dt
        for name in self.all_joints:
            cur = self.smoothed[name]
            self.smoothed[name] = float(cur - np.sign(cur) * min(abs(cur), step))

    def check_timeout(self, now, timeout_sec=0.5):
        """Check if tracking has timed out and transition to hold state."""
        if self.tracking_active and (now - self.last_valid_time > timeout_sec):
            self.tracking_active = False
            self.was_tracking_lost = True
            print(f"\n[TRACKING] {self.label} leg (IK) TRACKING LOST (timeout) - holding last target.")
            return True
        return False

    def get_targets(self):
        """Get current smoothed targets for all 6 leg joints."""
        return dict(self.smoothed)

    def is_active(self):
        return self.tracking_active

    def reset(self):
        """Reset to neutral standing pose."""
        for j in self.all_joints:
            self.smoothed[j] = 0.0
        self.last_raw = {j: 0.0 for j in self.all_joints}
        self.last_valid_time = 0.0
        self.prev_time = 0.0
        self.tracking_active = False
        self.was_tracking_lost = True
        self.resume_counter = 0
        self.valid_streak = 0
        self._last_call_time = 0.0
        self._last_landmarks = None
        self._last_waist_yaw = 0.0


class BilateralIKLegTracker:
    """Coordinates independent right- and left-leg IK tracking via map_legs_to_joints_ik()."""

    def __init__(self, joint_ranges):
        self.joint_ranges = joint_ranges
        self.right = IKLegTracker("Right", joint_ranges)
        self.left = IKLegTracker("Left", joint_ranges)
        self._ik_solvers = None  # (right_solver, left_solver) reused across frames

    def process_frame(self, world_landmarks, valid_right, valid_left, now,
                      neutral_offsets=None, waist_yaw=0.0, calibration_data=None):
        has_right = bool(valid_right and world_landmarks is not None)
        has_left = bool(valid_left and world_landmarks is not None)

        mapped = None
        raw_right = {}
        raw_left = {}

        if has_right or has_left:
            # Solve IK for valid legs only; avoid double-EMA so IKLegTracker manages ramp/rate-limiting cleanly
            mapped, self._ik_solvers = map_legs_to_joints_ik(
                world_landmarks,
                self.joint_ranges,
                waist_yaw=waist_yaw,
                ik_solvers=self._ik_solvers,
                calibration_data=calibration_data,
                valid_right=has_right,
                valid_left=has_left,
                apply_smoothing=False,
            )
            if has_right and mapped:
                raw_right = {j: mapped[j] for j in RIGHT_LEG_JOINTS if j in mapped}
            if has_left and mapped:
                raw_left = {j: mapped[j] for j in LEFT_LEG_JOINTS if j in mapped}

        # Extract right and left targets from mapped
        right_targets = {}
        left_targets = {}
        if mapped:
            for name in RIGHT_LEG_JOINTS:
                if name in mapped:
                    right_targets[name] = mapped[name]
            for name in LEFT_LEG_JOINTS:
                if name in mapped:
                    left_targets[name] = mapped[name]

        self.right.update(has_right, right_targets if has_right else None, raw_right, now, waist_yaw)
        self.left.update(has_left, left_targets if has_left else None, raw_left, now, waist_yaw)

    def check_timeouts(self, now, timeout_sec=0.5):
        r_timed_out = self.right.check_timeout(now, timeout_sec=timeout_sec)
        l_timed_out = self.left.check_timeout(now, timeout_sec=timeout_sec)
        return r_timed_out, l_timed_out

    def update_calibration(self, calibration_data):
        """Apply updated IK proportions to existing solvers and ramp smoothly without jumping."""
        if self._ik_solvers is not None and calibration_data is not None:
            right_solver, left_solver = self._ik_solvers
            if right_solver is not None:
                right_solver.update_proportions(get_ik_leg_proportions(calibration_data, "right"), preserve_state=True)
                right_solver.smoothed_angles = dict(self.right.smoothed)
            if left_solver is not None:
                left_solver.update_proportions(get_ik_leg_proportions(calibration_data, "left"), preserve_state=True)
                left_solver.smoothed_angles = dict(self.left.smoothed)
        # Re-ramp smoothing slightly so updated scale blends smoothly with zero step jump
        self.right.resume_counter = 0
        self.left.resume_counter = 0

    def reset_for_calibration(self):
        self.right.reset()
        self.left.reset()
        self._ik_solvers = None

CALIBRATION_TIMEOUT_SEC = 5.0
BASE_SMOOTHING_ALPHA = 0.25  # Slightly lower for smoother arm movement
RESUME_RAMP_FRAMES = 25
GRIPPER_SMOOTHING_ALPHA = 0.35  # Slightly lower for smoother gripper movement
HAND_CAL_DURATION_SEC = 1.0
HAND_CAL_MIN_SAMPLES = 3
MAX_HAND_WRIST_DIST_PX = 150.0
LABEL_HAND_WRIST_DIST_PX = 200.0
HAND_AMBIGUITY_MARGIN_PX = 25.0
HAND_LABEL_MATCH_BONUS_PX = 20.0  # Increased to prioritize handedness more strongly
HAND_TEMPORAL_BONUS_PX = 30.0  # New: stronger temporal continuity bonus
HAND_FPS_LOW_THRESHOLD = 25.0
HAND_FPS_HIGH_THRESHOLD = 28.0
MAX_HAND_CACHE_AGE_SEC = 0.25

# CSV_HEADER preserves Stage 1-3 column positions at the front for backwards compatibility,
# and appends Stage 4 leg tracking columns at the end.
CSV_HEADER = [
    "timestamp",
    # Right arm landmarks
    "r_shoulder_x", "r_shoulder_y", "r_shoulder_z",
    "r_elbow_x", "r_elbow_y", "r_elbow_z",
    "r_wrist_x", "r_wrist_y", "r_wrist_z",
    # Left arm landmarks
    "l_shoulder_x", "l_shoulder_y", "l_shoulder_z",
    "l_elbow_x", "l_elbow_y", "l_elbow_z",
    "l_wrist_x", "l_wrist_y", "l_wrist_z",
    # Right arm raw angles
    "r_raw_shoulder_pitch_rad", "r_raw_shoulder_roll_rad", "r_raw_elbow_rad",
    # Left arm raw angles
    "l_raw_shoulder_pitch_rad", "l_raw_shoulder_roll_rad", "l_raw_elbow_rad",
    # Right arm targets
    "target_right_shoulder_pitch_rad", "target_right_shoulder_roll_rad",
    "target_right_shoulder_yaw_rad", "target_right_elbow_rad", "target_right_wrist_roll_rad",
    # Left arm targets
    "target_left_shoulder_pitch_rad", "target_left_shoulder_roll_rad",
    "target_left_shoulder_yaw_rad", "target_left_elbow_rad", "target_left_wrist_roll_rad",
    # Right gripper targets
    "target_right_dex1_finger_joint_1_rad", "target_right_dex1_finger_joint_2_rad",
    # Left gripper targets
    "target_left_dex1_finger_joint_1_rad", "target_left_dex1_finger_joint_2_rad",
    # Hand closedness values
    "right_hand_closedness", "left_hand_closedness",
    # Hand calibration values (per hand)
    "right_hand_open_cal", "right_hand_fist_cal",
    "left_hand_open_cal", "left_hand_fist_cal",
    # Hand detection status
    "right_hand_detected", "left_hand_detected",
    # Tracking status per arm
    "right_tracking_status", "left_tracking_status",
    # Waist tracking
    "waist_yaw_rad", "waist_yaw_target_rad", "waist_tracking_status",
    "waist_neutral_offset_rad",
    # Stage 4: Right & Left leg landmarks and raw angles
    "r_hip_x", "r_hip_y", "r_hip_z",
    "r_knee_x", "r_knee_y", "r_knee_z",
    "r_ankle_x", "r_ankle_y", "r_ankle_z",
    "r_raw_hip_pitch_rad", "r_raw_hip_roll_rad", "r_raw_knee_rad",
    "l_hip_x", "l_hip_y", "l_hip_z",
    "l_knee_x", "l_knee_y", "l_knee_z",
    "l_ankle_x", "l_ankle_y", "l_ankle_z",
    "l_raw_hip_pitch_rad", "l_raw_hip_roll_rad", "l_raw_knee_rad",
    # Stage 4: Right leg targets
    "target_right_hip_pitch_rad", "target_right_hip_roll_rad",
    "target_right_hip_yaw_rad", "target_right_knee_rad",
    "target_right_ankle_pitch_rad", "target_right_ankle_roll_rad",
    # Stage 4: Left leg targets
    "target_left_hip_pitch_rad", "target_left_hip_roll_rad",
    "target_left_hip_yaw_rad", "target_left_knee_rad",
    "target_left_ankle_pitch_rad", "target_left_ankle_roll_rad",
    # Stage 4: Leg tracking status
    "right_leg_tracking_status", "left_leg_tracking_status",
]


class SessionRecorder:
    """Thread-safe CSV session recorder storing landmarks, raw angles, targets, and status for both arms and legs."""

    def __init__(self, recordings_dir=RECORDINGS_DIR):
        self.recordings_dir = os.path.abspath(recordings_dir)
        self._lock = threading.Lock()
        self.file_handle = None
        self.writer = None
        self.file_path = None
        self.start_time = 0.0
        self.row_count = 0
        # Track last valid targets for each arm to write during tracking loss
        self._last_valid_right_targets = None
        self._last_valid_left_targets = None
        self._last_valid_right_gripper = None
        self._last_valid_left_gripper = None
        self._last_valid_right_closedness = None
        self._last_valid_left_closedness = None
        self._last_valid_right_open_cal = None
        self._last_valid_right_fist_cal = None
        self._last_valid_left_open_cal = None
        self._last_valid_left_fist_cal = None
        self._last_valid_waist_target = None
        self._last_valid_waist_neutral = None
        # Track last valid leg targets
        self._last_valid_right_leg_targets = None
        self._last_valid_left_leg_targets = None

    @property
    def is_recording(self):
        with self._lock:
            return self.writer is not None

    def start(self):
        with self._lock:
            if self.writer is not None:
                return self.file_path
            os.makedirs(self.recordings_dir, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.file_path = os.path.join(self.recordings_dir, f"session_{stamp}.csv")
            self.file_handle = open(self.file_path, "w", newline="", encoding="utf-8")
            self.writer = csv.writer(self.file_handle)
            self.writer.writerow(CSV_HEADER)
            self.start_time = time.perf_counter()
            self.row_count = 0
            # Reset last valid tracking
            self._last_valid_right_targets = None
            self._last_valid_left_targets = None
            self._last_valid_right_gripper = None
            self._last_valid_left_gripper = None
            self._last_valid_right_closedness = None
            self._last_valid_left_closedness = None
            self._last_valid_right_open_cal = None
            self._last_valid_right_fist_cal = None
            self._last_valid_left_open_cal = None
            self._last_valid_left_fist_cal = None
            print(f"\n[REC] Recording started: {self.file_path}")
            return self.file_path

    def log_frame(self, world_landmarks, raw_right, raw_left, targets_right, targets_left,
                  tracking_right_valid, tracking_left_valid,
                  right_gripper_targets=None, left_gripper_targets=None,
                  right_closedness=None, left_closedness=None,
                  right_hand_detected=False, left_hand_detected=False,
                  right_open_cal=None, right_fist_cal=None,
                  left_open_cal=None, left_fist_cal=None,
                  waist_yaw_raw=None, waist_yaw_target=None, waist_tracking_active=False,
                  waist_neutral_offset=None,
                  raw_right_leg=None, raw_left_leg=None, targets_right_leg=None, targets_left_leg=None,
                  tracking_right_leg_valid=False, tracking_left_leg_valid=False):
        with self._lock:
            if self.writer is None:
                return
            ts = time.perf_counter() - self.start_time

            # Right arm landmarks
            if tracking_right_valid and world_landmarks is not None and raw_right is not None:
                s = get_landmark_3d(world_landmarks, RIGHT_SHOULDER)
                e = get_landmark_3d(world_landmarks, RIGHT_ELBOW)
                w = get_landmark_3d(world_landmarks, RIGHT_WRIST)
                r_lm_vals = [
                    f"{s[0]:.6f}", f"{s[1]:.6f}", f"{s[2]:.6f}",
                    f"{e[0]:.6f}", f"{e[1]:.6f}", f"{e[2]:.6f}",
                    f"{w[0]:.6f}", f"{w[1]:.6f}", f"{w[2]:.6f}",
                    f"{raw_right['right_shoulder_pitch_joint']:.6f}",
                    f"{raw_right['right_shoulder_roll_joint']:.6f}",
                    f"{raw_right['right_elbow_joint']:.6f}",
                ]
                r_status = "TRACKING"
            else:
                r_lm_vals = ["nan"] * 12
                r_status = "TRACKING_LOST"

            # Left arm landmarks
            if tracking_left_valid and world_landmarks is not None and raw_left is not None:
                s = get_landmark_3d(world_landmarks, LEFT_SHOULDER)
                e = get_landmark_3d(world_landmarks, LEFT_ELBOW)
                w = get_landmark_3d(world_landmarks, LEFT_WRIST)
                l_lm_vals = [
                    f"{s[0]:.6f}", f"{s[1]:.6f}", f"{s[2]:.6f}",
                    f"{e[0]:.6f}", f"{e[1]:.6f}", f"{e[2]:.6f}",
                    f"{w[0]:.6f}", f"{w[1]:.6f}", f"{w[2]:.6f}",
                    f"{raw_left['left_shoulder_pitch_joint']:.6f}",
                    f"{raw_left['left_shoulder_roll_joint']:.6f}",
                    f"{raw_left['left_elbow_joint']:.6f}",
                ]
                l_status = "TRACKING"
            else:
                l_lm_vals = ["nan"] * 12
                l_status = "TRACKING_LOST"

            # Right leg landmarks
            if tracking_right_leg_valid and world_landmarks is not None and raw_right_leg is not None:
                hip = get_landmark_3d(world_landmarks, RIGHT_HIP)
                knee = get_landmark_3d(world_landmarks, RIGHT_KNEE)
                ankle = get_landmark_3d(world_landmarks, RIGHT_ANKLE)
                # Handle both direct mode (joint angles) and IK mode (landmark positions or NaN)
                r_raw_pitch = raw_right_leg.get('right_hip_pitch_joint', float('nan'))
                r_raw_roll = raw_right_leg.get('right_hip_roll_joint', float('nan'))
                r_raw_knee = raw_right_leg.get('right_knee_joint', float('nan'))
                r_leg_lm_vals = [
                    f"{hip[0]:.6f}", f"{hip[1]:.6f}", f"{hip[2]:.6f}",
                    f"{knee[0]:.6f}", f"{knee[1]:.6f}", f"{knee[2]:.6f}",
                    f"{ankle[0]:.6f}", f"{ankle[1]:.6f}", f"{ankle[2]:.6f}",
                    f"{r_raw_pitch:.6f}" if np.isfinite(r_raw_pitch) else "nan",
                    f"{r_raw_roll:.6f}" if np.isfinite(r_raw_roll) else "nan",
                    f"{r_raw_knee:.6f}" if np.isfinite(r_raw_knee) else "nan",
                ]
                r_leg_status = "TRACKING"
            else:
                r_leg_lm_vals = ["nan"] * 12
                r_leg_status = "TRACKING_LOST"

            # Left leg landmarks
            if tracking_left_leg_valid and world_landmarks is not None and raw_left_leg is not None:
                hip = get_landmark_3d(world_landmarks, LEFT_HIP)
                knee = get_landmark_3d(world_landmarks, LEFT_KNEE)
                ankle = get_landmark_3d(world_landmarks, LEFT_ANKLE)
                l_raw_pitch = raw_left_leg.get('left_hip_pitch_joint', float('nan'))
                l_raw_roll = raw_left_leg.get('left_hip_roll_joint', float('nan'))
                l_raw_knee = raw_left_leg.get('left_knee_joint', float('nan'))
                l_leg_lm_vals = [
                    f"{hip[0]:.6f}", f"{hip[1]:.6f}", f"{hip[2]:.6f}",
                    f"{knee[0]:.6f}", f"{knee[1]:.6f}", f"{knee[2]:.6f}",
                    f"{ankle[0]:.6f}", f"{ankle[1]:.6f}", f"{ankle[2]:.6f}",
                    f"{l_raw_pitch:.6f}" if np.isfinite(l_raw_pitch) else "nan",
                    f"{l_raw_roll:.6f}" if np.isfinite(l_raw_roll) else "nan",
                    f"{l_raw_knee:.6f}" if np.isfinite(l_raw_knee) else "nan",
                ]
                l_leg_status = "TRACKING"
            else:
                l_leg_lm_vals = ["nan"] * 12
                l_leg_status = "TRACKING_LOST"

            # Right arm targets: use current if tracking, otherwise last valid
            if targets_right is not None:
                r_tgt_vals = [
                    f"{targets_right['right_shoulder_pitch_joint']:.6f}",
                    f"{targets_right['right_shoulder_roll_joint']:.6f}",
                    f"{targets_right['right_shoulder_yaw_joint']:.6f}",
                    f"{targets_right['right_elbow_joint']:.6f}",
                    f"{targets_right['right_wrist_roll_joint']:.6f}",
                ]
                # Update last valid
                self._last_valid_right_targets = targets_right
            elif self._last_valid_right_targets is not None:
                # Tracking lost - write last valid targets (hold position)
                r_tgt_vals = [
                    f"{self._last_valid_right_targets['right_shoulder_pitch_joint']:.6f}",
                    f"{self._last_valid_right_targets['right_shoulder_roll_joint']:.6f}",
                    f"{self._last_valid_right_targets['right_shoulder_yaw_joint']:.6f}",
                    f"{self._last_valid_right_targets['right_elbow_joint']:.6f}",
                    f"{self._last_valid_right_targets['right_wrist_roll_joint']:.6f}",
                ]
            else:
                # No previous valid data - write NaN (should only happen at start)
                r_tgt_vals = ["nan"] * 5

            # Left arm targets: use current if tracking, otherwise last valid
            if targets_left is not None:
                l_tgt_vals = [
                    f"{targets_left['left_shoulder_pitch_joint']:.6f}",
                    f"{targets_left['left_shoulder_roll_joint']:.6f}",
                    f"{targets_left['left_shoulder_yaw_joint']:.6f}",
                    f"{targets_left['left_elbow_joint']:.6f}",
                    f"{targets_left['left_wrist_roll_joint']:.6f}",
                ]
                # Update last valid
                self._last_valid_left_targets = targets_left
            elif self._last_valid_left_targets is not None:
                # Tracking lost - write last valid targets (hold position)
                l_tgt_vals = [
                    f"{self._last_valid_left_targets['left_shoulder_pitch_joint']:.6f}",
                    f"{self._last_valid_left_targets['left_shoulder_roll_joint']:.6f}",
                    f"{self._last_valid_left_targets['left_shoulder_yaw_joint']:.6f}",
                    f"{self._last_valid_left_targets['left_elbow_joint']:.6f}",
                    f"{self._last_valid_left_targets['left_wrist_roll_joint']:.6f}",
                ]
            else:
                # No previous valid data - write NaN
                l_tgt_vals = ["nan"] * 5

            # Right gripper targets
            if right_gripper_targets is not None:
                r_grip_vals = [
                    f"{right_gripper_targets.get('right_dex1_finger_joint_1', GRIPPER_OPEN_POS):.6f}",
                    f"{right_gripper_targets.get('right_dex1_finger_joint_2', GRIPPER_OPEN_POS):.6f}",
                ]
                self._last_valid_right_gripper = right_gripper_targets
            elif self._last_valid_right_gripper is not None:
                r_grip_vals = [
                    f"{self._last_valid_right_gripper.get('right_dex1_finger_joint_1', GRIPPER_OPEN_POS):.6f}",
                    f"{self._last_valid_right_gripper.get('right_dex1_finger_joint_2', GRIPPER_OPEN_POS):.6f}",
                ]
            else:
                r_grip_vals = ["nan"] * 2

            # Left gripper targets
            if left_gripper_targets is not None:
                l_grip_vals = [
                    f"{left_gripper_targets.get('left_dex1_finger_joint_1', GRIPPER_OPEN_POS):.6f}",
                    f"{left_gripper_targets.get('left_dex1_finger_joint_2', GRIPPER_OPEN_POS):.6f}",
                ]
                self._last_valid_left_gripper = left_gripper_targets
            elif self._last_valid_left_gripper is not None:
                l_grip_vals = [
                    f"{self._last_valid_left_gripper.get('left_dex1_finger_joint_1', GRIPPER_OPEN_POS):.6f}",
                    f"{self._last_valid_left_gripper.get('left_dex1_finger_joint_2', GRIPPER_OPEN_POS):.6f}",
                ]
            else:
                l_grip_vals = ["nan"] * 2

            # Hand closedness
            if right_closedness is not None:
                r_closed_val = f"{right_closedness:.6f}"
                self._last_valid_right_closedness = right_closedness
            elif self._last_valid_right_closedness is not None:
                r_closed_val = f"{self._last_valid_right_closedness:.6f}"
            else:
                r_closed_val = "nan"

            if left_closedness is not None:
                l_closed_val = f"{left_closedness:.6f}"
                self._last_valid_left_closedness = left_closedness
            elif self._last_valid_left_closedness is not None:
                l_closed_val = f"{self._last_valid_left_closedness:.6f}"
            else:
                l_closed_val = "nan"

            # Hand detection status
            r_hand_det = "DETECTED" if right_hand_detected else "LOST"
            l_hand_det = "DETECTED" if left_hand_detected else "LOST"

            # Hand calibration values
            if right_open_cal is not None:
                r_open_cal_val = f"{right_open_cal:.6f}"
                self._last_valid_right_open_cal = right_open_cal
            elif self._last_valid_right_open_cal is not None:
                r_open_cal_val = f"{self._last_valid_right_open_cal:.6f}"
            else:
                r_open_cal_val = "nan"

            if right_fist_cal is not None:
                r_fist_cal_val = f"{right_fist_cal:.6f}"
                self._last_valid_right_fist_cal = right_fist_cal
            elif self._last_valid_right_fist_cal is not None:
                r_fist_cal_val = f"{self._last_valid_right_fist_cal:.6f}"
            else:
                r_fist_cal_val = "nan"

            if left_open_cal is not None:
                l_open_cal_val = f"{left_open_cal:.6f}"
                self._last_valid_left_open_cal = left_open_cal
            elif self._last_valid_left_open_cal is not None:
                l_open_cal_val = f"{self._last_valid_left_open_cal:.6f}"
            else:
                l_open_cal_val = "nan"

            if left_fist_cal is not None:
                l_fist_cal_val = f"{left_fist_cal:.6f}"
                self._last_valid_left_fist_cal = left_fist_cal
            elif self._last_valid_left_fist_cal is not None:
                l_fist_cal_val = f"{self._last_valid_left_fist_cal:.6f}"
            else:
                l_fist_cal_val = "nan"

            # Waist data
            if waist_yaw_raw is not None:
                waist_raw_val = f"{waist_yaw_raw:.6f}"
            else:
                waist_raw_val = "nan"

            if waist_yaw_target is not None:
                waist_tgt_val = f"{waist_yaw_target:.6f}"
                self._last_valid_waist_target = waist_yaw_target
            elif self._last_valid_waist_target is not None:
                waist_tgt_val = f"{self._last_valid_waist_target:.6f}"
            else:
                waist_tgt_val = "nan"

            waist_status = "TRACKING" if waist_tracking_active else "LOST"

            if waist_neutral_offset is not None:
                waist_neutral_val = f"{waist_neutral_offset:.6f}"
                self._last_valid_waist_neutral = waist_neutral_offset
            elif self._last_valid_waist_neutral is not None:
                waist_neutral_val = f"{self._last_valid_waist_neutral:.6f}"
            else:
                waist_neutral_val = "nan"

            # Right leg targets
            if targets_right_leg is not None:
                r_leg_tgt_vals = [
                    f"{targets_right_leg['right_hip_pitch_joint']:.6f}",
                    f"{targets_right_leg['right_hip_roll_joint']:.6f}",
                    f"{targets_right_leg['right_hip_yaw_joint']:.6f}",
                    f"{targets_right_leg['right_knee_joint']:.6f}",
                    f"{targets_right_leg['right_ankle_pitch_joint']:.6f}",
                    f"{targets_right_leg['right_ankle_roll_joint']:.6f}",
                ]
                self._last_valid_right_leg_targets = targets_right_leg
            elif self._last_valid_right_leg_targets is not None:
                r_leg_tgt_vals = [
                    f"{self._last_valid_right_leg_targets['right_hip_pitch_joint']:.6f}",
                    f"{self._last_valid_right_leg_targets['right_hip_roll_joint']:.6f}",
                    f"{self._last_valid_right_leg_targets['right_hip_yaw_joint']:.6f}",
                    f"{self._last_valid_right_leg_targets['right_knee_joint']:.6f}",
                    f"{self._last_valid_right_leg_targets['right_ankle_pitch_joint']:.6f}",
                    f"{self._last_valid_right_leg_targets['right_ankle_roll_joint']:.6f}",
                ]
            else:
                r_leg_tgt_vals = ["nan"] * 6

            # Left leg targets
            if targets_left_leg is not None:
                l_leg_tgt_vals = [
                    f"{targets_left_leg['left_hip_pitch_joint']:.6f}",
                    f"{targets_left_leg['left_hip_roll_joint']:.6f}",
                    f"{targets_left_leg['left_hip_yaw_joint']:.6f}",
                    f"{targets_left_leg['left_knee_joint']:.6f}",
                    f"{targets_left_leg['left_ankle_pitch_joint']:.6f}",
                    f"{targets_left_leg['left_ankle_roll_joint']:.6f}",
                ]
                self._last_valid_left_leg_targets = targets_left_leg
            elif self._last_valid_left_leg_targets is not None:
                l_leg_tgt_vals = [
                    f"{self._last_valid_left_leg_targets['left_hip_pitch_joint']:.6f}",
                    f"{self._last_valid_left_leg_targets['left_hip_roll_joint']:.6f}",
                    f"{self._last_valid_left_leg_targets['left_hip_yaw_joint']:.6f}",
                    f"{self._last_valid_left_leg_targets['left_knee_joint']:.6f}",
                    f"{self._last_valid_left_leg_targets['left_ankle_pitch_joint']:.6f}",
                    f"{self._last_valid_left_leg_targets['left_ankle_roll_joint']:.6f}",
                ]
            else:
                l_leg_tgt_vals = ["nan"] * 6

            row = [
                f"{ts:.6f}",
                *r_lm_vals,
                *l_lm_vals,
                *r_tgt_vals,
                *l_tgt_vals,
                *r_grip_vals,
                *l_grip_vals,
                r_closed_val, l_closed_val,
                r_open_cal_val, r_fist_cal_val, l_open_cal_val, l_fist_cal_val,
                r_hand_det, l_hand_det,
                r_status, l_status,
                waist_raw_val, waist_tgt_val, waist_status, waist_neutral_val,
                *r_leg_lm_vals,
                *l_leg_lm_vals,
                *r_leg_tgt_vals,
                *l_leg_tgt_vals,
                r_leg_status, l_leg_status,
            ]
            self.writer.writerow(row)
            self.row_count += 1

    def stop(self):
        with self._lock:
            if self.writer is None:
                return None
            path = self.file_path
            rows = self.row_count
            self.file_handle.close()
            self.file_handle = None
            self.writer = None
            print(f"\n[REC] Recording stopped ({rows} rows): {path}")
            return path


class HandTracker:
    """Independent per-hand closedness tracking with smoothing, hold-on-loss, and smooth resume ramp."""

    def __init__(self, label, default_open=DEFAULT_HAND_CALIBRATION["right_open"], default_fist=DEFAULT_HAND_CALIBRATION["right_fist"]):
        self.label = label
        self.open_cal = default_open
        self.fist_cal = default_fist
        self.smoothed_closedness = 0.0  # Start at open
        self.smoothed_gripper_pos = GRIPPER_OPEN_POS
        self.last_closedness = None
        self.last_valid_time = 0.0
        self.tracking_active = False
        self.was_tracking_lost = True
        self.frame_counter = 0  # For every-second-frame processing
        self.resume_counter = 0  # For smooth resume ramp

    def update_calibration(self, open_val, fist_val):
        self.open_cal = open_val
        self.fist_cal = fist_val

    def update(self, hand_landmarks, wrist_pos, now, process_this_frame=True):
        """
        Update hand closedness from MediaPipe hand landmarks.
        hand_landmarks: list of 21 MediaPipe hand landmarks or None
        wrist_pos: 3D wrist position from pose landmarks (for matching)
        """
        if hand_landmarks is not None and len(hand_landmarks) >= 21 and process_this_frame:
            closedness = calculate_hand_closedness(hand_landmarks)
            if closedness is not None:
                self.last_valid_time = now
                self.last_closedness = closedness

                if self.was_tracking_lost:
                    self.was_tracking_lost = False
                    self.resume_counter = 0
                    print(f"\n[HAND] {self.label} hand tracking resumed smoothly.")

                self.tracking_active = True

                # Ramp up smoothing alpha during resume for smooth recovery
                if self.resume_counter < RESUME_RAMP_FRAMES:
                    self.resume_counter += 1
                    eff_alpha = GRIPPER_SMOOTHING_ALPHA * (self.resume_counter / RESUME_RAMP_FRAMES)
                else:
                    eff_alpha = GRIPPER_SMOOTHING_ALPHA

                # EMA smoothing for closedness with ramped alpha
                self.smoothed_closedness = (
                    eff_alpha * closedness
                    + (1.0 - eff_alpha) * self.smoothed_closedness
                )

                # Map to gripper position with same ramped alpha
                target_pos = map_closedness_to_gripper(
                    self.smoothed_closedness, self.open_cal, self.fist_cal
                )
                self.smoothed_gripper_pos = (
                    eff_alpha * target_pos
                    + (1.0 - eff_alpha) * self.smoothed_gripper_pos
                )
                return True

        # Hand not detected this frame
        if self.tracking_active and (now - self.last_valid_time > 0.5):
            # Timeout - hold last position
            self.tracking_active = False
            self.was_tracking_lost = True
            print(f"\n[HAND] {self.label} hand LOST - holding last gripper position.")
        elif hand_landmarks is not None:
            # Frame not processed (every-second-frame optimization) - keep last values
            pass

        return False

    def get_gripper_targets(self, gripper_joints):
        """Return dict of gripper joint targets."""
        return {name: self.smoothed_gripper_pos for name in gripper_joints}

    def reset(self):
        self.smoothed_closedness = 0.0
        self.smoothed_gripper_pos = GRIPPER_OPEN_POS
        self.resume_counter = 0


def robust_closedness_average(samples, min_samples=HAND_CAL_MIN_SAMPLES):
    """Compute outlier-resistant closedness average (20% trimmed mean for >=5, median for 3-4)."""
    valid = sorted(
        float(s)
        for s in samples
        if s is not None and np.isfinite(s) and 0.0 <= float(s) <= 1.0
    )
    if len(valid) < min_samples:
        return None
    if len(valid) >= 5:
        trim = max(1, len(valid) // 5)
        trimmed = valid[trim:-trim]
        if trimmed:
            return float(np.mean(trimmed))
    return float(np.median(valid))


class HandCalibrationSession:
    """Multi-frame (~1.0s) O/F hand calibration collector with per-hand robust averaging."""

    def __init__(self, duration_sec=HAND_CAL_DURATION_SEC, min_samples=HAND_CAL_MIN_SAMPLES):
        self.duration_sec = duration_sec
        self.min_samples = min_samples
        self.active = False
        self.mode = None  # "open" or "fist"
        self.start_time = 0.0
        self.right_samples = []
        self.left_samples = []
        self.status_message = ""
        self.status_until = 0.0

    def start(self, mode, now):
        if mode not in ("open", "fist"):
            raise ValueError(f"Unsupported hand calibration mode: {mode}")
        self.active = True
        self.mode = mode
        self.start_time = now
        self.right_samples = []
        self.left_samples = []
        self.status_message = ""
        print(f"\n[HAND CAL] Hold detected hand(s) {mode.upper()} for {self.duration_sec:.1f}s...")

    def add_samples(self, right_closedness, left_closedness, right_detected, left_detected):
        if not self.active:
            return
        if right_detected and right_closedness is not None and np.isfinite(right_closedness):
            self.right_samples.append(float(right_closedness))
        if left_detected and left_closedness is not None and np.isfinite(left_closedness):
            self.left_samples.append(float(left_closedness))

    def step(self, now, right_tracker, left_tracker, save_fn=save_hand_calibration):
        if not self.active:
            return None
        if (now - self.start_time) < self.duration_sec:
            return None

        r_val = robust_closedness_average(self.right_samples, self.min_samples)
        l_val = robust_closedness_average(self.left_samples, self.min_samples)

        updated_right = False
        updated_left = False
        if r_val is not None:
            if self.mode == "open":
                right_tracker.open_cal = r_val
            else:
                right_tracker.fist_cal = r_val
            updated_right = True
        if l_val is not None:
            if self.mode == "open":
                left_tracker.open_cal = l_val
            else:
                left_tracker.fist_cal = l_val
            updated_left = True

        saved = False
        parts = []
        if updated_right:
            parts.append(f"R={r_val:.2f}({len(self.right_samples)})")
        if updated_left:
            parts.append(f"L={l_val:.2f}({len(self.left_samples)})")

        if updated_right or updated_left:
            saved = bool(save_fn({
                "right_open": right_tracker.open_cal,
                "right_fist": right_tracker.fist_cal,
                "left_open": left_tracker.open_cal,
                "left_fist": left_tracker.fist_cal,
            }))
            self.status_message = f"CAL {self.mode.upper()} SAVED: {' '.join(parts)}"
            print(f"\n[HAND CAL] {self.status_message}")
        else:
            self.status_message = (
                f"CAL {self.mode.upper()} SKIPPED: insufficient samples "
                f"(R:{len(self.right_samples)} L:{len(self.left_samples)} < {self.min_samples})"
            )
            print(f"\n[HAND CAL] {self.status_message}; keeping previous calibration.")

        self.active = False
        self.status_until = now + 2.5
        return {
            "mode": self.mode,
            "updated_right": updated_right,
            "updated_left": updated_left,
            "r_val": r_val,
            "l_val": l_val,
            "saved": saved,
        }

    def get_hud_text(self, now):
        if self.active:
            elapsed = max(0.0, min(self.duration_sec, now - self.start_time))
            return (
                f"HAND CAL {self.mode.upper()}: {elapsed:.1f}/{self.duration_sec:.1f}s "
                f"(R:{len(self.right_samples)} L:{len(self.left_samples)})"
            )
        if self.status_message and now < self.status_until:
            return self.status_message
        return ""


def _hand_wrist_cost(
    hand_wrist_2d,
    hand_label,
    side,
    wrist_2d,
    prev_pos=None,
    max_dist=MAX_HAND_WRIST_DIST_PX,
    label_max_dist=LABEL_HAND_WRIST_DIST_PX,
    label_bonus_px=HAND_LABEL_MATCH_BONUS_PX,
    temporal_bonus_px=HAND_TEMPORAL_BONUS_PX,
):
    """Return (raw_dist, cost, label_matches) for assigning a hand to one wrist, or None if invalid."""
    if wrist_2d is None or hand_wrist_2d is None:
        return None
    raw_d = float(np.hypot(hand_wrist_2d[0] - wrist_2d[0], hand_wrist_2d[1] - wrist_2d[1]))
    # Frame is horizontally mirrored (cv2.flip(frame, 1)): MediaPipe "Left" = user's right hand.
    expected_label = "Left" if side == "right" else "Right"
    label_matches = (hand_label == expected_label)
    limit = label_max_dist if label_matches else max_dist
    if raw_d >= limit:
        return None

    cost = raw_d
    if label_matches:
        cost = max(0.0, cost - label_bonus_px)
    # Stronger temporal continuity: subtract bonus if hand stays near previous position
    if prev_pos is not None:
        prev_d = float(np.hypot(hand_wrist_2d[0] - prev_pos[0], hand_wrist_2d[1] - prev_pos[1]))
        if prev_d < temporal_bonus_px:
            cost = max(0.0, cost - temporal_bonus_px)
        else:
            cost += min(prev_d, 100.0)
    return (raw_d, cost, label_matches)


def assign_hands_to_wrists(
    detected_hands,
    right_wrist_2d,
    left_wrist_2d,
    prev_assignments=None,
    max_dist=MAX_HAND_WRIST_DIST_PX,
    label_max_dist=LABEL_HAND_WRIST_DIST_PX,
    ambiguity_margin=HAND_AMBIGUITY_MARGIN_PX,
):
    """Assign detected hands to right/left pose wrists strictly one-to-one.

    detected_hands: sequence of (hand_landmarks, hand_label, hand_wrist_2d).
    Returns (right_hand_landmarks, left_hand_landmarks).
    """
    if not detected_hands or (right_wrist_2d is None and left_wrist_2d is None):
        return None, None

    prev_r = prev_assignments.get("right") if prev_assignments else None
    prev_l = prev_assignments.get("left") if prev_assignments else None

    # Compute valid costs for each detected hand to right/left pose wrists
    r_costs = []
    l_costs = []
    for lm, label, hw in detected_hands:
        r_costs.append(_hand_wrist_cost(
            hw, label, "right", right_wrist_2d, prev_r,
            max_dist=max_dist, label_max_dist=label_max_dist,
            temporal_bonus_px=HAND_TEMPORAL_BONUS_PX,
        ))
        l_costs.append(_hand_wrist_cost(
            hw, label, "left", left_wrist_2d, prev_l,
            max_dist=max_dist, label_max_dist=label_max_dist,
            temporal_bonus_px=HAND_TEMPORAL_BONUS_PX,
        ))

    n = len(detected_hands)

    # Search best one-to-one two-hand pairing (i -> right, j -> left, i != j)
    two_hand_pairs = []
    for i in range(n):
        if r_costs[i] is None:
            continue
        for j in range(n):
            if i == j or l_costs[j] is None:
                continue
            total_cost = r_costs[i][1] + l_costs[j][1]
            two_hand_pairs.append((total_cost, i, j))

    if two_hand_pairs:
        two_hand_pairs.sort(key=lambda x: x[0])
        best_cost, best_i, best_j = two_hand_pairs[0]
        # When no prior assignment exists, reject symmetric/ambiguous two-hand swaps
        if prev_r is None and prev_l is None:
            for alt_cost, alt_i, alt_j in two_hand_pairs[1:]:
                if alt_i == best_j and alt_j == best_i:
                    if abs(alt_cost - best_cost) < ambiguity_margin:
                        return None, None
                    break
        return detected_hands[best_i][0], detected_hands[best_j][0]

    # Single-hand fallback: pick best single assignment while rejecting ambiguous wrist ties
    single_candidates = []
    for i in range(n):
        cr = r_costs[i]
        cl = l_costs[i]
        if cr is not None and cl is not None:
            if abs(cr[1] - cl[1]) < ambiguity_margin:
                continue  # Hand is ambiguous between right and left wrists
            if cr[1] < cl[1]:
                single_candidates.append((cr[1], "right", i))
            else:
                single_candidates.append((cl[1], "left", i))
        elif cr is not None:
            single_candidates.append((cr[1], "right", i))
        elif cl is not None:
            single_candidates.append((cl[1], "left", i))

    if not single_candidates:
        return None, None

    single_candidates.sort(key=lambda x: x[0])
    _, side, idx = single_candidates[0]
    if side == "right":
        return detected_hands[idx][0], None
    return None, detected_hands[idx][0]


class AdaptiveHandDetector:
    """Adaptive hand-detection scheduler: runs every 2nd frame below ~25 FPS with stale-cache expiry."""

    def __init__(
        self,
        fps_low_threshold=HAND_FPS_LOW_THRESHOLD,
        fps_high_threshold=HAND_FPS_HIGH_THRESHOLD,
        low_fps_frames=5,
        high_fps_frames=30,
        max_cache_age_sec=MAX_HAND_CACHE_AGE_SEC,
    ):
        self.fps_low_threshold = fps_low_threshold
        self.fps_high_threshold = fps_high_threshold
        self.low_fps_frames = low_fps_frames
        self.high_fps_frames = high_fps_frames
        self.max_cache_age_sec = max_cache_age_sec

        self.every_second_frame = False
        self._low_count = 0
        self._high_count = 0

        self.cached_right_hand = None
        self.cached_left_hand = None
        self.cached_right_time = None
        self.cached_left_time = None

    def observe_fps(self, fps):
        if fps <= 0.0 or not np.isfinite(fps):
            return self.every_second_frame
        if not self.every_second_frame:
            if fps < self.fps_low_threshold:
                self._low_count += 1
                if self._low_count >= self.low_fps_frames:
                    self.every_second_frame = True
                    self._low_count = 0
                    self._high_count = 0
            else:
                self._low_count = 0
        else:
            if fps >= self.fps_high_threshold:
                self._high_count += 1
                if self._high_count >= self.high_fps_frames:
                    self.every_second_frame = False
                    self._high_count = 0
                    self._low_count = 0
            else:
                self._high_count = 0
        return self.every_second_frame

    def should_run_detection(self, frame_idx):
        return (not self.every_second_frame) or (frame_idx % 2 == 0)

    def update_cache(self, now, right_hand, left_hand):
        if right_hand is not None:
            self.cached_right_hand = right_hand
            self.cached_right_time = now
        else:
            self.cached_right_hand = None
            self.cached_right_time = None

        if left_hand is not None:
            self.cached_left_hand = left_hand
            self.cached_left_time = now
        else:
            self.cached_left_hand = None
            self.cached_left_time = None

    def get_cached(self, now):
        r_hand = None
        l_hand = None
        if self.cached_right_hand is not None and self.cached_right_time is not None:
            if (now - self.cached_right_time) <= self.max_cache_age_sec:
                r_hand = self.cached_right_hand
            else:
                self.cached_right_hand = None
                self.cached_right_time = None

        if self.cached_left_hand is not None and self.cached_left_time is not None:
            if (now - self.cached_left_time) <= self.max_cache_age_sec:
                l_hand = self.cached_left_hand
            else:
                self.cached_left_hand = None
                self.cached_left_time = None

        return r_hand, l_hand, (r_hand is not None), (l_hand is not None)


class ArmTracker:
    """Independent per-arm tracking state, freeze-on-loss, smooth resume ramp, and per-joint One Euro filtering."""

    def __init__(
        self,
        label,
        arm_joints,
        default_hanging,
        min_cutoff=ARM_ONE_EURO_MIN_CUTOFF,
        beta=ARM_ONE_EURO_BETA,
        d_cutoff=ARM_ONE_EURO_D_CUTOFF,
    ):
        self.label = label
        self.arm_joints = list(arm_joints)
        self.default_hanging = dict(default_hanging)
        self.pitch_joint = f"{label.lower()}_shoulder_pitch_joint"
        self.roll_joint = f"{label.lower()}_shoulder_roll_joint"
        # wrist_roll remains held at 0.0 (forearm axial twist unobservable from 3 landmarks);
        # shoulder_yaw IS actively solved and tracked from forearm direction when elbow bends.
        self.unobservable = (f"{label.lower()}_wrist_roll_joint",)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.joint_filters = {
            name: OneEuroFilter(self.min_cutoff, self.beta, self.d_cutoff)
            for name in self.arm_joints
            if name not in self.unobservable
        }
        self.smoothed = dict(default_hanging)
        self.prev_pitch = None
        self.prev_roll = None
        self.last_raw = None
        self.last_valid_time = 0.0
        self.tracking_active = False
        self.was_tracking_lost = True
        self.resume_counter = 0

    def update(self, valid, mapped_targets, raw_angles, now):
        if valid and mapped_targets is not None and raw_angles is not None:
            self.last_valid_time = now
            self.prev_pitch = raw_angles[self.pitch_joint]
            self.prev_roll = raw_angles[self.roll_joint]
            self.last_raw = raw_angles

            if self.was_tracking_lost:
                self.was_tracking_lost = False
                self.resume_counter = 0
                for name, filt in self.joint_filters.items():
                    filt.reset(value=self.smoothed[name])
                print(f"\n[TRACKING] {self.label} arm resumed smoothly.")
            self.tracking_active = True

            if self.resume_counter < RESUME_RAMP_FRAMES:
                self.resume_counter += 1
                ramp = self.resume_counter / RESUME_RAMP_FRAMES
                beta_ramp = (self.resume_counter - 1) / max(1, RESUME_RAMP_FRAMES - 1)
                eff_min_cutoff = self.min_cutoff * max(0.05, ramp * ramp)
                eff_beta = self.beta * (beta_ramp * beta_ramp)
            else:
                eff_min_cutoff = self.min_cutoff
                eff_beta = self.beta

            for name in self.arm_joints:
                if name in self.unobservable:
                    self.smoothed[name] = 0.0
                else:
                    self.smoothed[name] = self.joint_filters[name].filter(
                        mapped_targets[name],
                        timestamp=now,
                        min_cutoff=eff_min_cutoff,
                        beta=eff_beta,
                    )
        else:
            if self.tracking_active:
                print(f"\n[TRACKING] {self.label} arm TRACKING LOST - freezing at last valid target.")
            self.tracking_active = False
            self.was_tracking_lost = True

    def check_timeout(self, now, timeout_sec=0.5):
        if self.tracking_active and (now - self.last_valid_time > timeout_sec):
            self.tracking_active = False
            self.was_tracking_lost = True
            print(f"\n[TRACKING] {self.label} arm TRACKING LOST (timeout) - freezing.")
            return True
        return False

    def reset(self):
        self.smoothed = dict(self.default_hanging)
        self.prev_pitch = 0.0
        self.prev_roll = 0.0
        for name, filt in self.joint_filters.items():
            filt.reset(value=self.smoothed[name])


class BilateralPoseTracker:
    """Coordinates independent right- and left-arm landmark + joint One Euro tracking via map_pose_to_joints()."""

    def __init__(
        self,
        joint_ranges,
        landmark_min_cutoff=LANDMARK_ONE_EURO_MIN_CUTOFF,
        landmark_beta=LANDMARK_ONE_EURO_BETA,
        landmark_d_cutoff=LANDMARK_ONE_EURO_D_CUTOFF,
        arm_min_cutoff=ARM_ONE_EURO_MIN_CUTOFF,
        arm_beta=ARM_ONE_EURO_BETA,
        arm_d_cutoff=ARM_ONE_EURO_D_CUTOFF,
    ):
        self.joint_ranges = joint_ranges
        self.right = ArmTracker(
            "Right",
            RIGHT_ARM_JOINTS,
            DEFAULT_RIGHT_ARM_HANGING,
            min_cutoff=arm_min_cutoff,
            beta=arm_beta,
            d_cutoff=arm_d_cutoff,
        )
        self.left = ArmTracker(
            "Left",
            LEFT_ARM_JOINTS,
            DEFAULT_LEFT_ARM_HANGING,
            min_cutoff=arm_min_cutoff,
            beta=arm_beta,
            d_cutoff=arm_d_cutoff,
        )
        self.right_landmark_filter = LandmarkOneEuroFilter(
            (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
            min_cutoff=landmark_min_cutoff,
            beta=landmark_beta,
            d_cutoff=landmark_d_cutoff,
        )
        self.left_landmark_filter = LandmarkOneEuroFilter(
            (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
            min_cutoff=landmark_min_cutoff,
            beta=landmark_beta,
            d_cutoff=landmark_d_cutoff,
        )
        self.last_filtered_landmarks = None

    def filter_world_landmarks(self, world_landmarks, valid_right, valid_left, now):
        """Filter right/left arm landmarks independently with separate One Euro filters."""
        if world_landmarks is None:
            return None
        filtered = world_landmarks
        if valid_right:
            if self.right.was_tracking_lost:
                self.right_landmark_filter.reset()
            filtered = self.right_landmark_filter.filter_landmarks(filtered, now)
        if valid_left:
            if self.left.was_tracking_lost:
                self.left_landmark_filter.reset()
            filtered = self.left_landmark_filter.filter_landmarks(filtered, now)
        self.last_filtered_landmarks = filtered
        return filtered

    def process_frame(self, world_landmarks, valid_right, valid_left, now, neutral_offsets=None, waist_yaw=0.0):
        has_right = bool(valid_right and world_landmarks is not None)
        has_left = bool(valid_left and world_landmarks is not None)

        mapped = None
        raw_right = None
        raw_left = None
        if has_right or has_left:
            filtered_landmarks = self.filter_world_landmarks(world_landmarks, has_right, has_left, now)
            mapped = map_pose_to_joints(
                filtered_landmarks,
                self.joint_ranges,
                neutral_offsets=neutral_offsets,
                prev_pitch=self.right.prev_pitch,
                prev_left_pitch=self.left.prev_pitch,
                waist_yaw=waist_yaw,
                prev_roll=self.right.prev_roll,
                prev_left_roll=self.left.prev_roll,
            )
            if has_right:
                raw_right = compute_raw_arm_angles(
                    filtered_landmarks,
                    prev_pitch=self.right.prev_pitch,
                    waist_yaw=waist_yaw,
                    prev_roll=self.right.prev_roll,
                )
            if has_left:
                raw_left = compute_raw_left_arm_angles(
                    filtered_landmarks,
                    prev_pitch=self.left.prev_pitch,
                    waist_yaw=waist_yaw,
                    prev_roll=self.left.prev_roll,
                )

        self.right.update(has_right, mapped, raw_right, now)
        self.left.update(has_left, mapped, raw_left, now)

    def check_timeouts(self, now, timeout_sec=0.5):
        r_timed_out = self.right.check_timeout(now, timeout_sec=timeout_sec)
        l_timed_out = self.left.check_timeout(now, timeout_sec=timeout_sec)
        return r_timed_out, l_timed_out

    def reset_for_calibration(self):
        self.right.reset()
        self.left.reset()
        self.right_landmark_filter.reset()
        self.left_landmark_filter.reset()
        self.last_filtered_landmarks = None


def _get_landmark_visibilities(landmarks, indices):
    """Return tuple of per-landmark visibility scores (0.0 if missing/invalid) for diagnostics."""
    if landmarks is None or len(landmarks) <= max(indices):
        return tuple(0.0 for _ in indices)
    vis_list = []
    for idx in indices:
        vis = getattr(landmarks[idx], "visibility", None)
        vis_list.append(float(vis) if (vis is not None and np.isfinite(vis)) else 0.0)
    return tuple(vis_list)


def _draw_arm_overlay(display_frame, image_landmarks, indices, valid, active_color):
    """Draw arm skeleton segments and joints safely in the webcam display frame."""
    h, w = display_frame.shape[:2]
    color = active_color if valid else (0, 0, 255)
    pts = []
    for idx in indices:
        lm = image_landmarks[idx]
        if lm.x is None or lm.y is None or not (np.isfinite(lm.x) and np.isfinite(lm.y)):
            pts.append(None)
            continue
        pt = (int(lm.x * w), int(lm.y * h))
        pts.append(pt)
    for i in range(len(pts) - 1):
        if pts[i] is not None and pts[i + 1] is not None:
            cv2.line(display_frame, pts[i], pts[i + 1], color, 4)
    for pt in pts:
        if pt is not None:
            cv2.circle(display_frame, pt, 8, color, -1)


def main(record_on_start=False, pose_model=None, leg_mode="direct", enable_waist=False):
    pose_variant, _, _ = get_pose_model_config(pose_model)

    # Validate leg_mode
    if leg_mode not in ("direct", "ik"):
        raise ValueError(f"Invalid leg_mode: {leg_mode}. Must be 'direct' or 'ik'")

    # Check IK availability (lazy import check)
    if leg_mode == "ik":
        import g1_common
        if not g1_common._check_ik_available():
            raise RuntimeError(f"IK mode requested but IK solver not available: {g1_common._IK_IMPORT_ERROR}")

    controller = G1RobotController()
    tracker = BilateralPoseTracker(controller.joint_ranges)

    # Initialize appropriate leg tracker based on mode
    if leg_mode == "ik":
        leg_tracker = BilateralIKLegTracker(controller.joint_ranges)
        leg_calibration = load_ik_leg_calibration()
        print(f"\n[LEG MODE] Using IK-based leg tracking (numerical IK solver)")
    else:
        leg_tracker = BilateralLegTracker(controller.joint_ranges)
        leg_calibration = load_leg_calibration()
        print(f"\n[LEG MODE] Using direct landmark-to-joint mapping")

    controller.reset_to_standing_pose(
        right_arm_pose=tracker.right.smoothed,
        left_arm_pose=tracker.left.smoothed,
    )

    neutral_offsets = load_calibration()
    waist_calibration = load_waist_calibration()
    waist_tracker = WaistTracker(neutral_offset=waist_calibration["neutral_waist_yaw"])
    recorder = SessionRecorder()
    if record_on_start:
        recorder.start()

    pose_queue = queue.Queue(maxsize=2)
    running = True
    waist_enabled = bool(enable_waist)
    calibration_requested = False
    calibration_deadline = 0.0
    arm_cal_samples = []
    waist_calibration_requested = False
    waist_calibration_deadline = 0.0
    leg_calibration_requested = False
    leg_calibration_deadline = 0.0

    # Track leg mode for HUD
    current_leg_mode = leg_mode

    # Shared status for webcam HUD overlay (bilateral keys)
    hud_state = {
        "calibrating": False,
        "recording": recorder.is_recording,
        "r_pitch_deg": 0.0,
        "r_roll_deg": 0.0,
        "r_yaw_deg": 0.0,
        "r_elbow_deg": 0.0,
        "l_pitch_deg": 0.0,
        "l_roll_deg": 0.0,
        "l_yaw_deg": 0.0,
        "l_elbow_deg": 0.0,
        "r_tracking_valid": False,
        "l_tracking_valid": False,
        "r_hand_detected": False,
        "l_hand_detected": False,
        "r_closedness": 0.0,
        "l_closedness": 0.0,
        "waist_enabled": waist_enabled,
        "waist_yaw_deg": 0.0,
        "waist_target_deg": 0.0,
        "waist_tracking_valid": False,
        "waist_calibrating": False,
        # Leg tracking HUD
        "r_hip_pitch_deg": 0.0,
        "r_hip_roll_deg": 0.0,
        "r_knee_deg": 0.0,
        "l_hip_pitch_deg": 0.0,
        "l_hip_roll_deg": 0.0,
        "l_knee_deg": 0.0,
        "r_leg_vis": (0.0, 0.0, 0.0),
        "l_leg_vis": (0.0, 0.0, 0.0),
        "r_leg_in_frame": (False, False, False),
        "l_leg_in_frame": (False, False, False),
        "r_leg_vision_reason": "NO_POSE",
        "l_leg_vision_reason": "NO_POSE",
        "r_leg_reason": "NO_POSE",
        "l_leg_reason": "NO_POSE",
        "r_leg_tracking_valid": False,
        "l_leg_tracking_valid": False,
        "leg_calibrating": False,
    }
    hud_lock = threading.Lock()

    def start_calibration():
        nonlocal calibration_requested, calibration_deadline, arm_cal_samples
        calibration_requested = True
        arm_cal_samples = []
        calibration_deadline = time.perf_counter() + CALIBRATION_TIMEOUT_SEC
        with hud_lock:
            hud_state["calibrating"] = True
        print("\n[CALIBRATION] Hold BOTH arms naturally at sides. Capturing stable samples...")

    def toggle_waist():
        nonlocal waist_enabled
        waist_enabled = not waist_enabled
        if not waist_enabled:
            waist_tracker.reset()
        with hud_lock:
            hud_state["waist_enabled"] = waist_enabled
        print(f"\n[WAIST] Live waist tracking {'ENABLED' if waist_enabled else 'LOCKED (neutral 0.0)'}.")

    def toggle_recording():
        if recorder.is_recording:
            recorder.stop()
        else:
            recorder.start()
        with hud_lock:
            hud_state["recording"] = recorder.is_recording

    def request_hand_calibration(mode):
        with hud_lock:
            hud_state["pending_hand_cal_mode"] = mode

    def start_waist_calibration():
        nonlocal waist_calibration_requested, waist_calibration_deadline
        waist_calibration_requested = True
        waist_calibration_deadline = time.perf_counter() + CALIBRATION_TIMEOUT_SEC
        with hud_lock:
            hud_state["waist_calibrating"] = True
        print("\n[WAIST CALIBRATION] Stand naturally facing camera. Waiting for a valid visible pose...")

    def start_leg_calibration():
        if current_leg_mode == "ik":
            start_ik_leg_calibration()
            return
        nonlocal leg_calibration_requested, leg_calibration_deadline
        leg_calibration_requested = True
        leg_calibration_deadline = time.perf_counter() + CALIBRATION_TIMEOUT_SEC
        with hud_lock:
            hud_state["leg_calibrating"] = True
        print("\n[LEG CALIBRATION] Stand naturally with feet shoulder-width apart. Waiting for a valid visible pose...")

    def start_ik_leg_calibration():
        """Start IK leg calibration - captures limb proportions from neutral standing pose."""
        nonlocal leg_calibration_requested, leg_calibration_deadline, current_leg_mode
        if current_leg_mode != "ik":
            print("\n[IK LEG CALIBRATION] Only available in IK mode (use --leg-mode ik)")
            return
        leg_calibration_requested = True
        leg_calibration_deadline = time.perf_counter() + CALIBRATION_TIMEOUT_SEC
        with hud_lock:
            hud_state["leg_calibrating"] = True
        print("\n[IK LEG CALIBRATION] Stand naturally with feet shoulder-width apart. Capturing limb proportions...")

    def vision_thread():
        nonlocal running
        cap = None
        pose_detector = None
        hand_detector = None
        try:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                print("Error: Could not open webcam")
                running = False
                return

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)

            # Initialize PoseLandmarker
            mp_model_path = ensure_pose_landmarker_model(model_variant=pose_variant)
            base_options = mp_python.BaseOptions(model_asset_path=mp_model_path)
            pose_options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                output_segmentation_masks=False,
            )
            pose_detector = vision.PoseLandmarker.create_from_options(pose_options)

            # Initialize HandLandmarker
            hand_model_path = ensure_hand_landmarker_model()
            hand_base_options = mp_python.BaseOptions(model_asset_path=hand_model_path)
            hand_options = HandLandmarkerOptions(
                base_options=hand_base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            hand_detector = vision.HandLandmarker.create_from_options(hand_options)

            start_t = time.perf_counter()
            prev_t = start_t
            last_ts_ms = -1
            fps = 0.0
            frame_idx = 0
            hand_scheduler = AdaptiveHandDetector()
            prev_hand_assignments = {"right": None, "left": None}
            # Assignment history for temporal consistency (prevent rapid flipping)
            assignment_history = {"right": [], "left": []}
            MAX_ASSIGNMENT_HISTORY = 5

            while running:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                ts_ms = int((time.perf_counter() - start_t) * 1000.0)
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms

                # Detect pose (every frame, unchanged)
                pose_result = pose_detector.detect_for_video(mp_image, ts_ms)
                display_frame = frame

                image_landmarks = pose_result.pose_landmarks[0] if pose_result.pose_landmarks else None
                world_landmarks = (
                    pose_result.pose_world_landmarks[0]
                    if pose_result.pose_world_landmarks
                    else None
                )

                # Check visibility for both arms and legs independently
                r_leg_diag, l_leg_diag = diagnose_bilateral_leg_tracking(
                    image_landmarks, world_landmarks
                )
                valid_right_leg = r_leg_diag["valid"]
                valid_left_leg = l_leg_diag["valid"]
                r_leg_vis = r_leg_diag["visibilities"]
                l_leg_vis = l_leg_diag["visibilities"]
                r_leg_in_parts = r_leg_diag["in_frame_parts"]
                l_leg_in_parts = l_leg_diag["in_frame_parts"]
                r_leg_vision_reason = r_leg_diag["reason"]
                l_leg_vision_reason = l_leg_diag["reason"]

                if image_landmarks is not None and world_landmarks is not None:
                    valid_right, valid_left = check_bilateral_landmark_visibility(
                        image_landmarks, world_landmarks
                    )
                else:
                    valid_right, valid_left = False, False

                # Adaptive hand detection (every frame >=25 FPS, every 2nd frame <25 FPS)
                now_hand = time.perf_counter()
                run_hand_det = hand_scheduler.should_run_detection(frame_idx)
                frame_idx += 1

                right_hand_landmarks = None
                left_hand_landmarks = None
                right_hand_detected = False
                left_hand_detected = False

                if run_hand_det:
                    hand_result = hand_detector.detect_for_video(mp_image, ts_ms)

                    if hand_result.hand_landmarks and image_landmarks is not None:
                        h, w = display_frame.shape[:2]
                        right_wrist_2d = None
                        left_wrist_2d = None

                        if valid_right:
                            rw = image_landmarks[RIGHT_WRIST]
                            if rw.x is not None and rw.y is not None and np.isfinite(rw.x) and np.isfinite(rw.y):
                                right_wrist_2d = (int(rw.x * w), int(rw.y * h))

                        if valid_left:
                            lw = image_landmarks[LEFT_WRIST]
                            if lw.x is not None and lw.y is not None and np.isfinite(lw.x) and np.isfinite(lw.y):
                                left_wrist_2d = (int(lw.x * w), int(lw.y * h))

                        detected_hands = []
                        handedness_list = hand_result.handedness or [[]] * len(hand_result.hand_landmarks)
                        for hand_landmarks, handedness in zip(hand_result.hand_landmarks, handedness_list):
                            hand_wrist = hand_landmarks[HAND_WRIST]
                            if (
                                hand_wrist.x is None
                                or hand_wrist.y is None
                                or not (np.isfinite(hand_wrist.x) and np.isfinite(hand_wrist.y))
                            ):
                                continue
                            hand_wrist_2d = (int(hand_wrist.x * w), int(hand_wrist.y * h))
                            hand_label = handedness[0].category_name if handedness else "Unknown"
                            detected_hands.append((hand_landmarks, hand_label, hand_wrist_2d))

                        # Compute stable previous position from history (median of recent positions)
                        def _stable_prev_pos(history):
                            if not history:
                                return None
                            xs = [p[0] for p in history]
                            ys = [p[1] for p in history]
                            return (float(np.median(xs)), float(np.median(ys)))

                        stable_prev = {
                            "right": _stable_prev_pos(assignment_history["right"]),
                            "left": _stable_prev_pos(assignment_history["left"]),
                        }

                        right_hand_landmarks, left_hand_landmarks = assign_hands_to_wrists(
                            detected_hands,
                            right_wrist_2d,
                            left_wrist_2d,
                            prev_assignments=stable_prev,
                        )

                        def _hand_px(hand_lms):
                            if hand_lms is None:
                                return None
                            hw = hand_lms[HAND_WRIST]
                            return (int(hw.x * w), int(hw.y * h))

                        # Update assignment history
                        for side, hand_lms in (("right", right_hand_landmarks), ("left", left_hand_landmarks)):
                            px = _hand_px(hand_lms)
                            if px is not None:
                                assignment_history[side].append(px)
                                if len(assignment_history[side]) > MAX_ASSIGNMENT_HISTORY:
                                    assignment_history[side].pop(0)

                        # Also update simple prev_hand_assignments for backward compatibility
                        prev_hand_assignments = {
                            "right": _hand_px(right_hand_landmarks),
                            "left": _hand_px(left_hand_landmarks),
                        }
                    else:
                        prev_hand_assignments = {"right": None, "left": None}

                    hand_scheduler.update_cache(now_hand, right_hand_landmarks, left_hand_landmarks)
                    right_hand_detected = right_hand_landmarks is not None
                    left_hand_detected = left_hand_landmarks is not None
                else:
                    (
                        right_hand_landmarks,
                        left_hand_landmarks,
                        right_hand_detected,
                        left_hand_detected,
                    ) = hand_scheduler.get_cached(now_hand)
                    if not valid_right:
                        right_hand_landmarks = None
                        right_hand_detected = False
                    if not valid_left:
                        left_hand_landmarks = None
                        left_hand_detected = False

                # Draw pose landmarks
                if image_landmarks is not None:
                    drawing_utils.draw_landmarks(
                        display_frame,
                        image_landmarks,
                        connections=PoseLandmarksConnections.POSE_LANDMARKS,
                    )
                    _draw_arm_overlay(
                        display_frame,
                        image_landmarks,
                        (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
                        valid_right,
                        (0, 255, 0),
                    )
                    _draw_arm_overlay(
                        display_frame,
                        image_landmarks,
                        (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
                        valid_left,
                        (255, 255, 0),
                    )
                    _draw_arm_overlay(
                        display_frame,
                        image_landmarks,
                        (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
                        valid_right_leg,
                        (0, 255, 0),
                    )
                    _draw_arm_overlay(
                        display_frame,
                        image_landmarks,
                        (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
                        valid_left_leg,
                        (255, 255, 0),
                    )

                # Draw hand landmarks and HUD
                if right_hand_landmarks is not None:
                    drawing_utils.draw_landmarks(
                        display_frame,
                        right_hand_landmarks,
                        connections=HAND_CONNECTIONS,
                    )
                    # Highlight wrist
                    h, w = display_frame.shape[:2]
                    rw = right_hand_landmarks[HAND_WRIST]
                    if rw.x is not None and rw.y is not None and np.isfinite(rw.x) and np.isfinite(rw.y):
                        cv2.circle(display_frame, (int(rw.x * w), int(rw.y * h)), 12, (0, 255, 255), 3)

                if left_hand_landmarks is not None:
                    drawing_utils.draw_landmarks(
                        display_frame,
                        left_hand_landmarks,
                        connections=HAND_CONNECTIONS,
                    )
                    # Highlight wrist
                    h, w = display_frame.shape[:2]
                    lw = left_hand_landmarks[HAND_WRIST]
                    if lw.x is not None and lw.y is not None and np.isfinite(lw.x) and np.isfinite(lw.y):
                        cv2.circle(display_frame, (int(lw.x * w), int(lw.y * h)), 12, (255, 0, 255), 3)

                # Compute waist yaw from landmarks
                waist_yaw_raw = None
                waist_valid = False
                if world_landmarks is not None:
                    waist_yaw_raw = compute_waist_yaw_from_landmarks(world_landmarks)
                    waist_valid = waist_yaw_raw is not None

                # Deliver latest frame status to control loop (drop stale item if full)
                # Payload now includes hand landmarks, detection status, hand cadence flag, waist yaw, and leg visibility
                payload = (
                    world_landmarks if (valid_right or valid_left or valid_right_leg or valid_left_leg) else None,
                    valid_right,
                    valid_left,
                    right_hand_landmarks,
                    left_hand_landmarks,
                    right_hand_detected,
                    left_hand_detected,
                    run_hand_det,
                    waist_yaw_raw,
                    waist_valid,
                    valid_right_leg,
                    valid_left_leg,
                )
                if pose_queue.full():
                    try:
                        pose_queue.get_nowait()
                    except queue.Empty:
                        pass
                try:
                    pose_queue.put_nowait(payload)
                except queue.Full:
                    pass

                # Lightweight FPS computation + adaptive hand cadence
                now_t = time.perf_counter()
                dt = now_t - prev_t
                prev_t = now_t
                if dt > 0:
                    inst_fps = 1.0 / dt
                    fps = inst_fps if fps == 0.0 else (0.9 * fps + 0.1 * inst_fps)
                hand_every_2nd = hand_scheduler.observe_fps(fps)

                with hud_lock:
                    hud_state["fps"] = fps
                    hud_state["hand_every_2nd"] = hand_every_2nd
                    is_cal = hud_state["calibrating"]
                    is_rec = hud_state["recording"]
                    r_pitch = hud_state["r_pitch_deg"]
                    r_roll = hud_state["r_roll_deg"]
                    r_yaw = hud_state.get("r_yaw_deg", 0.0)
                    r_elbow = hud_state["r_elbow_deg"]
                    l_pitch = hud_state["l_pitch_deg"]
                    l_roll = hud_state["l_roll_deg"]
                    l_yaw = hud_state.get("l_yaw_deg", 0.0)
                    l_elbow = hud_state["l_elbow_deg"]
                    r_tracking = hud_state["r_tracking_valid"]
                    l_tracking = hud_state["l_tracking_valid"]
                    r_hand_detected = hud_state.get("r_hand_detected", False)
                    l_hand_detected = hud_state.get("l_hand_detected", False)
                    r_raw_closedness = hud_state.get("r_raw_closedness", 0.0)
                    l_raw_closedness = hud_state.get("l_raw_closedness", 0.0)
                    r_norm_closedness = hud_state.get("r_norm_closedness", 0.0)
                    l_norm_closedness = hud_state.get("l_norm_closedness", 0.0)
                    r_open_cal = hud_state.get("r_open_cal", 0.15)
                    r_fist_cal = hud_state.get("r_fist_cal", 0.85)
                    l_open_cal = hud_state.get("l_open_cal", 0.15)
                    l_fist_cal = hud_state.get("l_fist_cal", 0.85)
                    r_grip_pct = hud_state.get("r_grip_pct", 0.0)
                    l_grip_pct = hud_state.get("l_grip_pct", 0.0)
                    hand_cal_hud = hud_state.get("hand_cal_hud", "")
                    waist_enabled_hud = hud_state.get("waist_enabled", False)
                    waist_yaw_deg = hud_state.get("waist_yaw_deg", 0.0)
                    waist_target_deg = hud_state.get("waist_target_deg", 0.0)
                    waist_tracking_valid = hud_state.get("waist_tracking_valid", False)
                    is_waist_cal = hud_state.get("waist_calibrating", False)
                    # Leg tracking HUD + live diagnostics
                    hud_state["r_leg_vis"] = r_leg_vis
                    hud_state["l_leg_vis"] = l_leg_vis
                    hud_state["r_leg_in_frame"] = r_leg_in_parts
                    hud_state["l_leg_in_frame"] = l_leg_in_parts
                    hud_state["r_leg_vision_reason"] = r_leg_vision_reason
                    hud_state["l_leg_vision_reason"] = l_leg_vision_reason
                    r_hip_pitch_deg = hud_state.get("r_hip_pitch_deg", 0.0)
                    r_hip_roll_deg = hud_state.get("r_hip_roll_deg", 0.0)
                    r_knee_deg = hud_state.get("r_knee_deg", 0.0)
                    r_raw_hp = hud_state.get("r_raw_hip_pitch_deg", 0.0)
                    r_raw_hr = hud_state.get("r_raw_hip_roll_deg", 0.0)
                    r_raw_kn = hud_state.get("r_raw_knee_deg", 0.0)
                    r_act_hp = hud_state.get("r_act_hip_pitch_deg", 0.0)
                    r_act_hr = hud_state.get("r_act_hip_roll_deg", 0.0)
                    r_act_kn = hud_state.get("r_act_knee_deg", 0.0)
                    r_ctrl_hp = hud_state.get("r_ctrl_hip_pitch", 0.0)
                    r_ctrl_hr = hud_state.get("r_ctrl_hip_roll", 0.0)
                    r_ctrl_kn = hud_state.get("r_ctrl_knee", 0.0)
                    l_hip_pitch_deg = hud_state.get("l_hip_pitch_deg", 0.0)
                    l_hip_roll_deg = hud_state.get("l_hip_roll_deg", 0.0)
                    l_knee_deg = hud_state.get("l_knee_deg", 0.0)
                    l_raw_hp = hud_state.get("l_raw_hip_pitch_deg", 0.0)
                    l_raw_hr = hud_state.get("l_raw_hip_roll_deg", 0.0)
                    l_raw_kn = hud_state.get("l_raw_knee_deg", 0.0)
                    l_act_hp = hud_state.get("l_act_hip_pitch_deg", 0.0)
                    l_act_hr = hud_state.get("l_act_hip_roll_deg", 0.0)
                    l_act_kn = hud_state.get("l_act_knee_deg", 0.0)
                    l_ctrl_hp = hud_state.get("l_ctrl_hip_pitch", 0.0)
                    l_ctrl_hr = hud_state.get("l_ctrl_hip_roll", 0.0)
                    l_ctrl_kn = hud_state.get("l_ctrl_knee", 0.0)
                    r_leg_tracking_valid = hud_state.get("r_leg_tracking_valid", False)
                    l_leg_tracking_valid = hud_state.get("l_leg_tracking_valid", False)
                    r_leg_reason = hud_state.get("r_leg_reason", r_leg_vision_reason)
                    l_leg_reason = hud_state.get("l_leg_reason", l_leg_vision_reason)
                    is_leg_cal = hud_state.get("leg_calibrating", False)
                    # Waist, arm & leg calibration HUD timeouts (already holding hud_lock)
                    now_viz = time.perf_counter()
                    arm_cal_hud = hud_state.get("arm_cal_hud", "")
                    arm_cal_until = hud_state.get("arm_cal_until", 0.0)
                    if arm_cal_hud and now_viz > arm_cal_until:
                        arm_cal_hud = ""
                        hud_state["arm_cal_hud"] = ""
                    waist_cal_hud = hud_state.get("waist_cal_hud", "")
                    waist_cal_until = hud_state.get("waist_cal_until", 0.0)
                    if waist_cal_hud and now_viz > waist_cal_until:
                        waist_cal_hud = ""
                        hud_state["waist_cal_hud"] = ""
                    leg_cal_hud = hud_state.get("leg_cal_hud", "")
                    leg_cal_until = hud_state.get("leg_cal_until", 0.0)
                    if leg_cal_hud and now_viz > leg_cal_until:
                        leg_cal_hud = ""
                        hud_state["leg_cal_hud"] = ""

                # Right arm HUD
                if r_tracking:
                    cv2.putText(
                        display_frame,
                        f"R P:{r_pitch:+.0f} R:{r_roll:+.0f} Y:{r_yaw:+.0f} E:{r_elbow:+.0f} deg",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 0),
                        2,
                    )
                else:
                    cv2.putText(
                        display_frame,
                        "RIGHT: TRACKING LOST",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 0, 255),
                        2,
                    )

                # Left arm HUD
                if l_tracking:
                    cv2.putText(
                        display_frame,
                        f"L P:{l_pitch:+.0f} R:{l_roll:+.0f} Y:{l_yaw:+.0f} E:{l_elbow:+.0f} deg",
                        (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 0),
                        2,
                    )
                else:
                    cv2.putText(
                        display_frame,
                        "LEFT: TRACKING LOST",
                        (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 0, 255),
                        2,
                    )

                # Hand detection HUD (enhanced with raw/calibrated closedness, gripper %, calibration status)
                hand_hud_y = 80
                if r_hand_detected:
                    # Right hand: raw closedness, norm closedness, gripper %, calibration
                    cv2.putText(
                        display_frame,
                        f"R HAND: raw={r_raw_closedness:.2f} norm={r_norm_closedness:.2f} grip={r_grip_pct:.0f}% cal=[{r_open_cal:.2f}/{r_fist_cal:.2f}]",
                        (10, hand_hud_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 255, 255),
                        1,
                    )
                else:
                    cv2.putText(
                        display_frame,
                        f"R HAND: LOST  (cal=[{r_open_cal:.2f}/{r_fist_cal:.2f}])",
                        (10, hand_hud_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 0, 255),
                        1,
                    )
                hand_hud_y += 20
                if l_hand_detected:
                    # Left hand: raw closedness, norm closedness, gripper %, calibration
                    cv2.putText(
                        display_frame,
                        f"L HAND: raw={l_raw_closedness:.2f} norm={l_norm_closedness:.2f} grip={l_grip_pct:.0f}% cal=[{l_open_cal:.2f}/{l_fist_cal:.2f}]",
                        (10, hand_hud_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 0, 255),
                        1,
                    )
                else:
                    cv2.putText(
                        display_frame,
                        f"L HAND: LOST  (cal=[{l_open_cal:.2f}/{l_fist_cal:.2f}])",
                        (10, hand_hud_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 0, 255),
                        1,
                    )

                # Waist tracking HUD
                waist_hud_y = hand_hud_y + 25
                if not waist_enabled_hud:
                    waist_text = "WAIST: LOCKED (0.0 deg) - press 'T' to enable"
                    waist_color = (180, 180, 180)
                else:
                    waist_color = (255, 165, 0) if waist_tracking_valid else (0, 0, 255)
                    waist_text = f"WAIST: raw={waist_yaw_deg:+.1f} deg target={waist_target_deg:+.1f} deg ({'TRACKING' if waist_tracking_valid else 'LOST'})"
                cv2.putText(
                    display_frame,
                    waist_text,
                    (10, waist_hud_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    waist_color,
                    1,
                )

                # Leg tracking HUD + live diagnostics (non-overlapping 2-line per leg layout)
                leg_hud_y = waist_hud_y + 22
                r_leg_color = (0, 255, 0) if r_leg_tracking_valid else (0, 0, 255)
                l_leg_color = (255, 255, 0) if l_leg_tracking_valid else (0, 0, 255)
                r_inf_str = "".join("Y" if ok else "N" for ok in r_leg_in_parts)
                l_inf_str = "".join("Y" if ok else "N" for ok in l_leg_in_parts)
                r_state_str = "TRACKING" if r_leg_tracking_valid else f"LOST: {r_leg_reason}"
                l_state_str = "TRACKING" if l_leg_tracking_valid else f"LOST: {l_leg_reason}"

                # Show mode indicator
                mode_str = f" [{current_leg_mode.upper()}]"
                cv2.putText(
                    display_frame,
                    f"R LEG{mode_str} [{r_state_str}] vis(H/K/A)={r_leg_vis[0]:.2f}/{r_leg_vis[1]:.2f}/{r_leg_vis[2]:.2f} inF={r_inf_str}",
                    (10, leg_hud_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    r_leg_color,
                    1,
                )
                leg_hud_y += 17

                # Get additional IK joint values
                r_hip_yaw_deg = hud_state.get("r_hip_yaw_deg", 0.0)
                r_ankle_pitch_deg = hud_state.get("r_ankle_pitch_deg", 0.0)
                r_ankle_roll_deg = hud_state.get("r_ankle_roll_deg", 0.0)
                r_act_hip_yaw_deg = hud_state.get("r_act_hip_yaw_deg", 0.0)
                r_act_ankle_pitch_deg = hud_state.get("r_act_ankle_pitch_deg", 0.0)
                r_act_ankle_roll_deg = hud_state.get("r_act_ankle_roll_deg", 0.0)
                r_ctrl_hip_yaw = hud_state.get("r_ctrl_hip_yaw", 0.0)
                r_ctrl_ankle_pitch = hud_state.get("r_ctrl_ankle_pitch", 0.0)
                r_ctrl_ankle_roll = hud_state.get("r_ctrl_ankle_roll", 0.0)
                l_hip_yaw_deg = hud_state.get("l_hip_yaw_deg", 0.0)
                l_ankle_pitch_deg = hud_state.get("l_ankle_pitch_deg", 0.0)
                l_ankle_roll_deg = hud_state.get("l_ankle_roll_deg", 0.0)
                l_act_hip_yaw_deg = hud_state.get("l_act_hip_yaw_deg", 0.0)
                l_act_ankle_pitch_deg = hud_state.get("l_act_ankle_pitch_deg", 0.0)
                l_act_ankle_roll_deg = hud_state.get("l_act_ankle_roll_deg", 0.0)
                l_ctrl_hip_yaw = hud_state.get("l_ctrl_hip_yaw", 0.0)
                l_ctrl_ankle_pitch = hud_state.get("l_ctrl_ankle_pitch", 0.0)
                l_ctrl_ankle_roll = hud_state.get("l_ctrl_ankle_roll", 0.0)

                if current_leg_mode == "ik":
                    # IK mode: show all 6 joints
                    cv2.putText(
                        display_frame,
                        (
                            f"  tgt=P:{r_hip_pitch_deg:+.0f} R:{r_hip_roll_deg:+.0f} Y:{r_hip_yaw_deg:+.0f} "
                            f"K:{r_knee_deg:+.0f} AP:{r_ankle_pitch_deg:+.0f} AR:{r_ankle_roll_deg:+.0f}"
                        ),
                        (10, leg_hud_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.41,
                        r_leg_color,
                        1,
                    )
                    leg_hud_y += 17
                    cv2.putText(
                        display_frame,
                        (
                            f"  act=P:{r_act_hp:+.0f} R:{r_act_hr:+.0f} Y:{r_act_hip_yaw_deg:+.0f} "
                            f"K:{r_act_kn:+.0f} AP:{r_act_ankle_pitch_deg:+.0f} AR:{r_act_ankle_roll_deg:+.0f}"
                        ),
                        (10, leg_hud_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.41,
                        r_leg_color,
                        1,
                    )
                    leg_hud_y += 17
                    cv2.putText(
                        display_frame,
                        (
                            f"  ctrl=P:{r_ctrl_hp:+.1f} R:{r_ctrl_hr:+.1f} Y:{r_ctrl_hip_yaw:+.1f} "
                            f"K:{r_ctrl_kn:+.1f} AP:{r_ctrl_ankle_pitch:+.1f} AR:{r_ctrl_ankle_roll:+.1f}"
                        ),
                        (10, leg_hud_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.41,
                        r_leg_color,
                        1,
                    )
                else:
                    # Direct mode: show 3 joints
                    cv2.putText(
                        display_frame,
                        (
                            f"  raw=({r_raw_hp:+.0f},{r_raw_hr:+.0f},{r_raw_kn:+.0f}) "
                            f"tgt=({r_hip_pitch_deg:+.0f},{r_hip_roll_deg:+.0f},{r_knee_deg:+.0f}) "
                            f"act=({r_act_hp:+.0f},{r_act_hr:+.0f},{r_act_kn:+.0f}) "
                            f"ctrl=({r_ctrl_hp:+.1f},{r_ctrl_hr:+.1f},{r_ctrl_kn:+.1f})"
                        ),
                        (10, leg_hud_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.41,
                        r_leg_color,
                        1,
                    )
                leg_hud_y += 20

                cv2.putText(
                    display_frame,
                    f"L LEG{mode_str} [{l_state_str}] vis(H/K/A)={l_leg_vis[0]:.2f}/{l_leg_vis[1]:.2f}/{l_leg_vis[2]:.2f} inF={l_inf_str}",
                    (10, leg_hud_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    l_leg_color,
                    1,
                )
                leg_hud_y += 17

                if current_leg_mode == "ik":
                    # IK mode: show all 6 joints
                    cv2.putText(
                        display_frame,
                        (
                            f"  tgt=P:{l_hip_pitch_deg:+.0f} R:{l_hip_roll_deg:+.0f} Y:{l_hip_yaw_deg:+.0f} "
                            f"K:{l_knee_deg:+.0f} AP:{l_ankle_pitch_deg:+.0f} AR:{l_ankle_roll_deg:+.0f}"
                        ),
                        (10, leg_hud_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.41,
                        l_leg_color,
                        1,
                    )
                    leg_hud_y += 17
                    cv2.putText(
                        display_frame,
                        (
                            f"  act=P:{l_act_hp:+.0f} R:{l_act_hr:+.0f} Y:{l_act_hip_yaw_deg:+.0f} "
                            f"K:{l_act_kn:+.0f} AP:{l_act_ankle_pitch_deg:+.0f} AR:{l_act_ankle_roll_deg:+.0f}"
                        ),
                        (10, leg_hud_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.41,
                        l_leg_color,
                        1,
                    )
                    leg_hud_y += 17
                    cv2.putText(
                        display_frame,
                        (
                            f"  ctrl=P:{l_ctrl_hp:+.1f} R:{l_ctrl_hr:+.1f} Y:{l_ctrl_hip_yaw:+.1f} "
                            f"K:{l_ctrl_kn:+.1f} AP:{l_ctrl_ankle_pitch:+.1f} AR:{l_ctrl_ankle_roll:+.1f}"
                        ),
                        (10, leg_hud_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.41,
                        l_leg_color,
                        1,
                    )
                else:
                    # Direct mode: show 3 joints
                    cv2.putText(
                        display_frame,
                        (
                            f"  raw=({l_raw_hp:+.0f},{l_raw_hr:+.0f},{l_raw_kn:+.0f}) "
                            f"tgt=({l_hip_pitch_deg:+.0f},{l_hip_roll_deg:+.0f},{l_knee_deg:+.0f}) "
                            f"act=({l_act_hp:+.0f},{l_act_hr:+.0f},{l_act_kn:+.0f}) "
                            f"ctrl=({l_ctrl_hp:+.1f},{l_ctrl_hr:+.1f},{l_ctrl_kn:+.1f})"
                        ),
                        (10, leg_hud_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.41,
                        l_leg_color,
                        1,
                    )

                cal_hud_y = leg_hud_y + 25
                if is_cal:
                    cv2.putText(
                        display_frame,
                        "CALIBRATING: Hold BOTH arms naturally at sides...",
                        (10, cal_hud_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                    )
                elif arm_cal_hud:
                    arm_cal_color = (0, 255, 0) if "SAVED" in arm_cal_hud else (0, 0, 255)
                    cv2.putText(
                        display_frame,
                        arm_cal_hud,
                        (10, cal_hud_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        arm_cal_color,
                        2,
                    )

                if hand_cal_hud:
                    hud_color = (0, 255, 255) if "HAND CAL" in hand_cal_hud else (0, 255, 0)
                    cv2.putText(
                        display_frame,
                        hand_cal_hud,
                        (10, cal_hud_y + 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        hud_color,
                        2,
                    )

                # Waist calibration HUD (status prompt while calibrating, or completion message)
                waist_cal_display = waist_cal_hud
                if is_waist_cal and not waist_cal_display:
                    waist_cal_display = "WAIST CALIBRATING: Stand naturally facing camera..."
                if waist_cal_display:
                    cv2.putText(
                        display_frame,
                        waist_cal_display,
                        (10, cal_hud_y + 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 255),
                        2,
                    )

                leg_cal_display = leg_cal_hud
                if is_leg_cal and not leg_cal_display:
                    leg_cal_display = "LEG CALIBRATING: Stand naturally facing camera..."
                if leg_cal_display:
                    cv2.putText(
                        display_frame,
                        leg_cal_display,
                        (10, cal_hud_y + 75),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 255),
                        2,
                    )

                if is_rec:
                    cv2.putText(
                        display_frame,
                        "REC",
                        (display_frame.shape[1] - 90, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )

                hand_mode_tag = "1/2 frames" if hand_every_2nd else "1/1 frames"
                cv2.putText(
                    display_frame,
                    f"FPS: {fps:.1f} | Pose: {pose_variant} | Hand: {hand_mode_tag}",
                    (10, display_frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )

                cv2.imshow("MediaPipe Pose - CameraBot Part 2", display_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    running = False
                    break
                elif key in (ord("c"), ord("C")):
                    start_calibration()
                elif key in (ord("r"), ord("R")):
                    toggle_recording()
                elif key in (ord("o"), ord("O")):
                    request_hand_calibration("open")
                elif key in (ord("f"), ord("F")):
                    request_hand_calibration("fist")
                elif key in (ord("w"), ord("W")):
                    start_waist_calibration()
                elif key in (ord("l"), ord("L")):
                    start_leg_calibration()
                elif key in (ord("i"), ord("I")):
                    start_ik_leg_calibration()
                elif key in (ord("t"), ord("T")):
                    toggle_waist()
        except Exception as exc:
            print(f"\nError in webcam/MediaPipe vision pipeline: {exc}")
            running = False
        finally:
            if cap is not None:
                cap.release()
            cv2.destroyAllWindows()
            if pose_detector is not None:
                pose_detector.close()
            if hand_detector is not None:
                hand_detector.close()

    def key_callback(key):
        nonlocal running
        if key == 256:  # ESC
            running = False
            print("\nExiting...")
        elif key in (67, 99):  # C / c
            start_calibration()
        elif key == 82:  # R
            toggle_recording()
        elif key in (79, 111):  # O / o
            request_hand_calibration("open")
        elif key in (70, 102):  # F / f
            request_hand_calibration("fist")
        elif key in (87, 119):  # W / w
            start_waist_calibration()
        elif key in (76, 108):  # L / l
            start_leg_calibration()
        elif key in (73, 105):  # I / i
            start_ik_leg_calibration()
        elif key in (84, 116):  # T / t
            toggle_waist()

    print(f"\n=== POSE-TO-MUJOCO CONTROL STARTED (PART 2 - BILATERAL | Pose: {pose_variant} | Leg: {current_leg_mode.upper()}) ===")
    print("Controls:")
    print("  - Move BOTH arms in front of the webcam")
    print("  - Press 'C' (in MuJoCo viewer or webcam window) to calibrate neutral pose for both arms")
    print("  - Press 'R' (in MuJoCo viewer or webcam window) to start/stop CSV recording")
    print("  - Press 'O' in webcam window to capture OPEN hand calibration for detected hand(s)")
    print("  - Press 'F' in webcam window to capture FIST hand calibration for detected hand(s)")
    print("  - Press 'T' (in MuJoCo viewer or webcam window) to toggle waist yaw tracking (default: locked neutral)")
    print("  - Press 'W' (in MuJoCo viewer or webcam window) to calibrate waist neutral yaw")
    print("  - Press 'L' (in MuJoCo viewer or webcam window) to calibrate leg neutral pose (direct mode)")
    if current_leg_mode == "ik":
        print("  - Press 'I' (in MuJoCo viewer or webcam window) to calibrate IK leg proportions (IK mode)")
    print("  - Press 'q' in webcam window or ESC in MuJoCo viewer to exit\n")

    vision_t = threading.Thread(target=vision_thread, daemon=True)
    vision_t.start()

    # Load hand calibration
    hand_calibration = load_hand_calibration()

    # Hand trackers + multi-frame calibration session
    right_hand_tracker = HandTracker("Right", hand_calibration["right_open"], hand_calibration["right_fist"])
    left_hand_tracker = HandTracker("Left", hand_calibration["left_open"], hand_calibration["left_fist"])
    hand_cal_session = HandCalibrationSession()

    # Bilateral tracking state
    last_print = 0.0
    last_world_landmarks = None
    last_record_time = 0.0
    # Waist tracking state (initialized before loop for when no vision data yet)
    waist_yaw_target = 0.0
    waist_yaw_raw = 0.0
    waist_valid = False

    with mujoco.viewer.launch_passive(controller.model, controller.data, key_callback=key_callback) as viewer:
        viewer.cam.distance = 2.5
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -15
        viewer.cam.lookat = [0, 0, 1.0]
        viewer.sync()

        while viewer.is_running() and running:
            now = time.perf_counter()

            # Drain latest vision state
            latest_payload = None
            while True:
                try:
                    latest_payload = pose_queue.get_nowait()
                except queue.Empty:
                    break

            if latest_payload is not None:
                (world_landmarks, valid_right, valid_left,
                 right_hand_landmarks, left_hand_landmarks,
                 right_hand_detected, left_hand_detected,
                 ran_hand_det,
                 waist_yaw_raw, waist_valid,
                 valid_right_leg, valid_left_leg) = latest_payload

                if world_landmarks is not None:
                    last_world_landmarks = world_landmarks

                if waist_enabled:
                    # Update waist tracker before arm compensation so arm compensation uses calibrated/smoothed waist
                    waist_tracker.update(waist_yaw_raw, now, waist_valid)
                    waist_yaw_target = waist_tracker.get_target()
                else:
                    waist_yaw_target = 0.0

                if calibration_requested and world_landmarks is not None and valid_right and valid_left:
                    arm_cal_samples.append(compute_calibration_offsets(world_landmarks, waist_yaw=waist_yaw_target))
                    if len(arm_cal_samples) >= 5:
                        neutral_offsets = {
                            k: float(np.median([s[k] for s in arm_cal_samples]))
                            for k in arm_cal_samples[0]
                        }
                        if save_calibration(neutral_offsets):
                            print(f"[CALIBRATION] Success! Neutral pose calibrated across {len(arm_cal_samples)} frames (both arms).")
                            with hud_lock:
                                hud_state["arm_cal_hud"] = "ARM CAL SAVED: Neutral pose calibrated (R+L)"
                                hud_state["arm_cal_until"] = now + 3.0
                        else:
                            print("[CALIBRATION] Failed to write calibration file.")
                            with hud_lock:
                                hud_state["arm_cal_hud"] = "ARM CAL FAILED: write error"
                                hud_state["arm_cal_until"] = now + 3.0
                        tracker.reset_for_calibration()
                        calibration_requested = False
                        arm_cal_samples = []
                        with hud_lock:
                            hud_state["calibrating"] = False
                else:
                    tracker.process_frame(
                        world_landmarks,
                        valid_right,
                        valid_left,
                        now,
                        neutral_offsets=neutral_offsets,
                        waist_yaw=waist_yaw_target,
                    )

                # Process leg tracking (legs attach to pelvis below waist_yaw_joint, so do not rotate by torso waist_yaw)
                if current_leg_mode == "ik":
                    leg_tracker.process_frame(
                        world_landmarks,
                        valid_right_leg,
                        valid_left_leg,
                        now,
                        neutral_offsets=None,  # IK uses calibration_data parameter
                        waist_yaw=0.0,
                        calibration_data=leg_calibration,
                    )
                else:
                    leg_tracker.process_frame(
                        world_landmarks,
                        valid_right_leg,
                        valid_left_leg,
                        now,
                        neutral_offsets=leg_calibration,
                        waist_yaw=0.0,
                    )

                # Handle waist calibration capture when visible
                if waist_calibration_requested and waist_valid:
                    # Use current raw waist yaw as neutral offset; next update() yields relative ~0.0 rad
                    new_neutral = waist_yaw_raw
                    waist_calibration = {"neutral_waist_yaw": new_neutral}
                    if save_waist_calibration(waist_calibration):
                        waist_tracker.neutral_offset = new_neutral
                        waist_tracker.update(waist_yaw_raw, now, True)
                        waist_yaw_target = waist_tracker.get_target()
                        print(f"[WAIST CALIBRATION] Success! Neutral waist yaw set to {np.degrees(new_neutral):+.1f} deg.")
                        with hud_lock:
                            hud_state["waist_cal_hud"] = f"WAIST CAL SAVED: neutral={np.degrees(new_neutral):+.1f} deg"
                            hud_state["waist_cal_until"] = now + 2.5
                    else:
                        print("[WAIST CALIBRATION] Failed to write calibration file.")
                        with hud_lock:
                            hud_state["waist_cal_hud"] = "WAIST CAL FAILED: write error"
                            hud_state["waist_cal_until"] = now + 2.5
                    waist_calibration_requested = False
                    with hud_lock:
                        hud_state["waist_calibrating"] = False

                # Handle leg calibration capture when visible
                if leg_calibration_requested and (valid_right_leg or valid_left_leg) and world_landmarks is not None:
                    if current_leg_mode == "ik":
                        # IK leg calibration - captures limb proportions safely for visible leg(s)
                        try:
                            new_ik_cal = compute_ik_leg_calibration_offsets(
                                world_landmarks,
                                waist_yaw=0.0,
                                existing_calibration=leg_calibration,
                                valid_right=valid_right_leg,
                                valid_left=valid_left_leg,
                            )
                            if save_ik_leg_calibration(new_ik_cal):
                                leg_calibration = new_ik_cal
                                leg_tracker.update_calibration(leg_calibration)
                                cal_sides = "+".join(
                                    s for s, v in (("R", valid_right_leg), ("L", valid_left_leg)) if v
                                )
                                print(f"\n[IK LEG CALIBRATION] Success! Limb proportions captured ({cal_sides}).")
                                with hud_lock:
                                    hud_state["leg_cal_hud"] = f"IK LEG CAL SAVED: proportions ({cal_sides})"
                                    hud_state["leg_cal_until"] = now + 2.5
                            else:
                                print("\n[IK LEG CALIBRATION] Failed to write calibration file.")
                                with hud_lock:
                                    hud_state["leg_cal_hud"] = "IK LEG CAL FAILED: write error"
                                    hud_state["leg_cal_until"] = now + 2.5
                        except Exception as exc:
                            print(f"\n[IK LEG CALIBRATION] Failed: {exc}")
                            with hud_lock:
                                hud_state["leg_cal_hud"] = "IK LEG CAL FAILED: invalid pose"
                                hud_state["leg_cal_until"] = now + 2.5
                    else:
                        # Direct mode leg calibration - captures neutral offsets
                        leg_calibration = compute_leg_calibration_offsets(world_landmarks, waist_yaw=0.0)
                        if save_leg_calibration(leg_calibration):
                            print("\n[LEG CALIBRATION] Success! Neutral leg pose calibrated.")
                            with hud_lock:
                                hud_state["leg_cal_hud"] = "LEG CAL SAVED: neutral pose captured"
                                hud_state["leg_cal_until"] = now + 2.5
                        else:
                            print("\n[LEG CALIBRATION] Failed to write calibration file.")
                            with hud_lock:
                                hud_state["leg_cal_hud"] = "LEG CAL FAILED: write error"
                                hud_state["leg_cal_until"] = now + 2.5
                    leg_calibration_requested = False
                    with hud_lock:
                        hud_state["leg_calibrating"] = False

                # Update hand trackers (only process EMA on fresh detection frames)
                if right_hand_detected and right_hand_landmarks is not None and valid_right:
                    right_wrist_pos = get_landmark_3d(world_landmarks, RIGHT_WRIST) if world_landmarks is not None else None
                    right_hand_tracker.update(right_hand_landmarks, right_wrist_pos, now, process_this_frame=ran_hand_det)
                else:
                    right_hand_tracker.update(None, None, now, process_this_frame=True)

                if left_hand_detected and left_hand_landmarks is not None and valid_left:
                    left_wrist_pos = get_landmark_3d(world_landmarks, LEFT_WRIST) if world_landmarks is not None else None
                    left_hand_tracker.update(left_hand_landmarks, left_wrist_pos, now, process_this_frame=ran_hand_det)
                else:
                    left_hand_tracker.update(None, None, now, process_this_frame=True)

                if hand_cal_session.active and ran_hand_det:
                    hand_cal_session.add_samples(
                        right_hand_tracker.last_closedness,
                        left_hand_tracker.last_closedness,
                        bool(right_hand_detected and valid_right),
                        bool(left_hand_detected and valid_left),
                    )

                with hud_lock:
                    hud_state["r_tracking_valid"] = tracker.right.tracking_active
                    hud_state["l_tracking_valid"] = tracker.left.tracking_active
                    hud_state["r_hand_detected"] = right_hand_tracker.tracking_active
                    hud_state["l_hand_detected"] = left_hand_tracker.tracking_active
                    hud_state["r_closedness"] = right_hand_tracker.smoothed_closedness
                    hud_state["l_closedness"] = left_hand_tracker.smoothed_closedness
                    # Raw closedness (before calibration mapping)
                    hud_state["r_raw_closedness"] = right_hand_tracker.last_closedness if right_hand_tracker.last_closedness is not None else 0.0
                    hud_state["l_raw_closedness"] = left_hand_tracker.last_closedness if left_hand_tracker.last_closedness is not None else 0.0
                    # Calibration values
                    hud_state["r_open_cal"] = right_hand_tracker.open_cal
                    hud_state["r_fist_cal"] = right_hand_tracker.fist_cal
                    hud_state["l_open_cal"] = left_hand_tracker.open_cal
                    hud_state["l_fist_cal"] = left_hand_tracker.fist_cal
                    # Normalized closedness (after calibration mapping, 0=open, 1=closed)
                    if right_hand_tracker.fist_cal > right_hand_tracker.open_cal and right_hand_tracker.last_closedness is not None:
                        r_norm = (right_hand_tracker.last_closedness - right_hand_tracker.open_cal) / (right_hand_tracker.fist_cal - right_hand_tracker.open_cal)
                        hud_state["r_norm_closedness"] = float(np.clip(r_norm, 0.0, 1.0))
                    else:
                        hud_state["r_norm_closedness"] = 0.0
                    if left_hand_tracker.fist_cal > left_hand_tracker.open_cal and left_hand_tracker.last_closedness is not None:
                        l_norm = (left_hand_tracker.last_closedness - left_hand_tracker.open_cal) / (left_hand_tracker.fist_cal - left_hand_tracker.open_cal)
                        hud_state["l_norm_closedness"] = float(np.clip(l_norm, 0.0, 1.0))
                    else:
                        hud_state["l_norm_closedness"] = 0.0
                    # Gripper percentage (0% = open, 100% = closed)
                    r_grip_pct = (right_hand_tracker.smoothed_gripper_pos - GRIPPER_OPEN_POS) / (GRIPPER_CLOSED_POS - GRIPPER_OPEN_POS) * 100
                    l_grip_pct = (left_hand_tracker.smoothed_gripper_pos - GRIPPER_OPEN_POS) / (GRIPPER_CLOSED_POS - GRIPPER_OPEN_POS) * 100
                    hud_state["r_grip_pct"] = float(np.clip(r_grip_pct, 0, 100))
                    hud_state["l_grip_pct"] = float(np.clip(l_grip_pct, 0, 100))
                    if tracker.right.tracking_active:
                        hud_state["r_pitch_deg"] = np.degrees(tracker.right.smoothed["right_shoulder_pitch_joint"])
                        hud_state["r_roll_deg"] = np.degrees(tracker.right.smoothed["right_shoulder_roll_joint"])
                        hud_state["r_yaw_deg"] = np.degrees(tracker.right.smoothed["right_shoulder_yaw_joint"])
                        hud_state["r_elbow_deg"] = np.degrees(tracker.right.smoothed["right_elbow_joint"])
                    if tracker.left.tracking_active:
                        hud_state["l_pitch_deg"] = np.degrees(tracker.left.smoothed["left_shoulder_pitch_joint"])
                        hud_state["l_roll_deg"] = np.degrees(tracker.left.smoothed["left_shoulder_roll_joint"])
                        hud_state["l_yaw_deg"] = np.degrees(tracker.left.smoothed["left_shoulder_yaw_joint"])
                        hud_state["l_elbow_deg"] = np.degrees(tracker.left.smoothed["left_elbow_joint"])
                    # Waist HUD
                    hud_state["waist_yaw_deg"] = np.degrees(waist_yaw_raw) if waist_valid else 0.0
                    hud_state["waist_target_deg"] = np.degrees(waist_yaw_target)
                    hud_state["waist_tracking_valid"] = waist_tracker.tracking_active
                    # Leg HUD + diagnostics
                    right_leg_targets = leg_tracker.right.get_targets()
                    left_leg_targets = leg_tracker.left.get_targets()

                    # Target angles (all 6 joints in IK mode, 3 in direct mode)
                    hud_state["r_hip_pitch_deg"] = np.degrees(right_leg_targets.get("right_hip_pitch_joint", 0.0))
                    hud_state["r_hip_roll_deg"] = np.degrees(right_leg_targets.get("right_hip_roll_joint", 0.0))
                    hud_state["r_hip_yaw_deg"] = np.degrees(right_leg_targets.get("right_hip_yaw_joint", 0.0))
                    hud_state["r_knee_deg"] = np.degrees(right_leg_targets.get("right_knee_joint", 0.0))
                    hud_state["r_ankle_pitch_deg"] = np.degrees(right_leg_targets.get("right_ankle_pitch_joint", 0.0))
                    hud_state["r_ankle_roll_deg"] = np.degrees(right_leg_targets.get("right_ankle_roll_joint", 0.0))
                    hud_state["l_hip_pitch_deg"] = np.degrees(left_leg_targets.get("left_hip_pitch_joint", 0.0))
                    hud_state["l_hip_roll_deg"] = np.degrees(left_leg_targets.get("left_hip_roll_joint", 0.0))
                    hud_state["l_hip_yaw_deg"] = np.degrees(left_leg_targets.get("left_hip_yaw_joint", 0.0))
                    hud_state["l_knee_deg"] = np.degrees(left_leg_targets.get("left_knee_joint", 0.0))
                    hud_state["l_ankle_pitch_deg"] = np.degrees(left_leg_targets.get("left_ankle_pitch_joint", 0.0))
                    hud_state["l_ankle_roll_deg"] = np.degrees(left_leg_targets.get("left_ankle_roll_joint", 0.0))

                    # Raw angles (computed directly in direct mode or pre-smoothing IK solution in IK mode)
                    hud_state["r_raw_hip_pitch_deg"] = np.degrees(leg_tracker.right.last_raw.get("right_hip_pitch_joint", 0.0))
                    hud_state["r_raw_hip_roll_deg"] = np.degrees(leg_tracker.right.last_raw.get("right_hip_roll_joint", 0.0))
                    hud_state["r_raw_knee_deg"] = np.degrees(leg_tracker.right.last_raw.get("right_knee_joint", 0.0))
                    hud_state["l_raw_hip_pitch_deg"] = np.degrees(leg_tracker.left.last_raw.get("left_hip_pitch_joint", 0.0))
                    hud_state["l_raw_hip_roll_deg"] = np.degrees(leg_tracker.left.last_raw.get("left_hip_roll_joint", 0.0))
                    hud_state["l_raw_knee_deg"] = np.degrees(leg_tracker.left.last_raw.get("left_knee_joint", 0.0))

                    # Actual and control values (all 6 joints for IK mode)
                    hud_state["r_act_hip_pitch_deg"] = np.degrees(float(controller.data.qpos[controller.qpos_indices["right_hip_pitch_joint"]]))
                    hud_state["r_act_hip_roll_deg"] = np.degrees(float(controller.data.qpos[controller.qpos_indices["right_hip_roll_joint"]]))
                    hud_state["r_act_hip_yaw_deg"] = np.degrees(float(controller.data.qpos[controller.qpos_indices["right_hip_yaw_joint"]]))
                    hud_state["r_act_knee_deg"] = np.degrees(float(controller.data.qpos[controller.qpos_indices["right_knee_joint"]]))
                    hud_state["r_act_ankle_pitch_deg"] = np.degrees(float(controller.data.qpos[controller.qpos_indices["right_ankle_pitch_joint"]]))
                    hud_state["r_act_ankle_roll_deg"] = np.degrees(float(controller.data.qpos[controller.qpos_indices["right_ankle_roll_joint"]]))
                    hud_state["l_act_hip_pitch_deg"] = np.degrees(float(controller.data.qpos[controller.qpos_indices["left_hip_pitch_joint"]]))
                    hud_state["l_act_hip_roll_deg"] = np.degrees(float(controller.data.qpos[controller.qpos_indices["left_hip_roll_joint"]]))
                    hud_state["l_act_hip_yaw_deg"] = np.degrees(float(controller.data.qpos[controller.qpos_indices["left_hip_yaw_joint"]]))
                    hud_state["l_act_knee_deg"] = np.degrees(float(controller.data.qpos[controller.qpos_indices["left_knee_joint"]]))
                    hud_state["l_act_ankle_pitch_deg"] = np.degrees(float(controller.data.qpos[controller.qpos_indices["left_ankle_pitch_joint"]]))
                    hud_state["l_act_ankle_roll_deg"] = np.degrees(float(controller.data.qpos[controller.qpos_indices["left_ankle_roll_joint"]]))
                    hud_state["r_ctrl_hip_pitch"] = float(controller.data.ctrl[controller.actuator_ids["right_hip_pitch_joint"]])
                    hud_state["r_ctrl_hip_roll"] = float(controller.data.ctrl[controller.actuator_ids["right_hip_roll_joint"]])
                    hud_state["r_ctrl_hip_yaw"] = float(controller.data.ctrl[controller.actuator_ids["right_hip_yaw_joint"]])
                    hud_state["r_ctrl_knee"] = float(controller.data.ctrl[controller.actuator_ids["right_knee_joint"]])
                    hud_state["r_ctrl_ankle_pitch"] = float(controller.data.ctrl[controller.actuator_ids["right_ankle_pitch_joint"]])
                    hud_state["r_ctrl_ankle_roll"] = float(controller.data.ctrl[controller.actuator_ids["right_ankle_roll_joint"]])
                    hud_state["l_ctrl_hip_pitch"] = float(controller.data.ctrl[controller.actuator_ids["left_hip_pitch_joint"]])
                    hud_state["l_ctrl_hip_roll"] = float(controller.data.ctrl[controller.actuator_ids["left_hip_roll_joint"]])
                    hud_state["l_ctrl_hip_yaw"] = float(controller.data.ctrl[controller.actuator_ids["left_hip_yaw_joint"]])
                    hud_state["l_ctrl_knee"] = float(controller.data.ctrl[controller.actuator_ids["left_knee_joint"]])
                    hud_state["l_ctrl_ankle_pitch"] = float(controller.data.ctrl[controller.actuator_ids["left_ankle_pitch_joint"]])
                    hud_state["l_ctrl_ankle_roll"] = float(controller.data.ctrl[controller.actuator_ids["left_ankle_roll_joint"]])
                    hud_state["r_leg_tracking_valid"] = leg_tracker.right.tracking_active
                    hud_state["l_leg_tracking_valid"] = leg_tracker.left.tracking_active
                    r_vis_rsn = hud_state.get("r_leg_vision_reason", "NO_POSE")
                    l_vis_rsn = hud_state.get("l_leg_vision_reason", "NO_POSE")
                    hud_state["r_leg_reason"] = (
                        "OK" if leg_tracker.right.tracking_active
                        else (f"WAIT({leg_tracker.right.valid_streak}/{LEG_VALID_FRAMES})" if r_vis_rsn == "OK" else r_vis_rsn)
                    )
                    hud_state["l_leg_reason"] = (
                        "OK" if leg_tracker.left.tracking_active
                        else (f"WAIT({leg_tracker.left.valid_streak}/{LEG_VALID_FRAMES})" if l_vis_rsn == "OK" else l_vis_rsn)
                    )

            # Multi-frame (~1.0s) O/F hand calibration state machine & persistence
            with hud_lock:
                pending_hand_mode = hud_state.pop("pending_hand_cal_mode", None)
            if pending_hand_mode is not None:
                hand_cal_session.start(pending_hand_mode, now)

            cal_result = hand_cal_session.step(now, right_hand_tracker, left_hand_tracker)
            with hud_lock:
                hud_state["hand_cal_hud"] = hand_cal_session.get_hud_text(now)
                if cal_result is not None:
                    hud_state["r_open_cal"] = right_hand_tracker.open_cal
                    hud_state["r_fist_cal"] = right_hand_tracker.fist_cal
                    hud_state["l_open_cal"] = left_hand_tracker.open_cal
                    hud_state["l_fist_cal"] = left_hand_tracker.fist_cal

            # Also treat stale vision stream (>0.5s without valid landmarks) as tracking lost per arm & waist
            r_timed_out, l_timed_out = tracker.check_timeouts(now, timeout_sec=0.5)
            w_timed_out = waist_tracker.check_timeout(now, timeout_sec=0.5)
            if r_timed_out or l_timed_out or w_timed_out:
                with hud_lock:
                    if r_timed_out:
                        hud_state["r_tracking_valid"] = False
                    if l_timed_out:
                        hud_state["l_tracking_valid"] = False
                    if w_timed_out:
                        hud_state["waist_tracking_valid"] = False

            # Handle arm calibration timeout even if no frames arrive
            if calibration_requested and now > calibration_deadline:
                calibration_requested = False
                with hud_lock:
                    hud_state["calibrating"] = False
                    hud_state["arm_cal_hud"] = "ARM CAL TIMEOUT: Arms not clearly visible"
                    hud_state["arm_cal_until"] = now + 3.0
                print(
                    f"\n[CALIBRATION] Failed: both arms were not clearly visible within "
                    f"{CALIBRATION_TIMEOUT_SEC:.1f}s. Keeping previous calibration."
                )

            # Handle waist calibration timeout even if no frames arrive
            if waist_calibration_requested and now > waist_calibration_deadline:
                waist_calibration_requested = False
                with hud_lock:
                    hud_state["waist_calibrating"] = False
                    hud_state["waist_cal_hud"] = "WAIST CAL TIMEOUT: torso not visible"
                    hud_state["waist_cal_until"] = now + 2.5
                print(
                    f"\n[WAIST CALIBRATION] Failed: torso not clearly visible within "
                    f"{CALIBRATION_TIMEOUT_SEC:.1f}s. Keeping previous calibration."
                )

            # Handle leg calibration timeout even if no frames arrive
            if leg_calibration_requested and now > leg_calibration_deadline:
                leg_calibration_requested = False
                with hud_lock:
                    hud_state["leg_calibrating"] = False
                    hud_state["leg_cal_hud"] = "LEG CAL TIMEOUT: legs not visible"
                    hud_state["leg_cal_until"] = now + 2.5
                print(
                    f"\n[LEG CALIBRATION] Failed: legs not clearly visible within "
                    f"{CALIBRATION_TIMEOUT_SEC:.1f}s. Keeping previous calibration."
                )

            # Check leg tracking timeouts
            r_leg_timed_out, l_leg_timed_out = leg_tracker.check_timeouts(now, timeout_sec=0.5)
            if r_leg_timed_out or l_leg_timed_out:
                with hud_lock:
                    if r_leg_timed_out:
                        hud_state["r_leg_tracking_valid"] = False
                    if l_leg_timed_out:
                        hud_state["l_leg_tracking_valid"] = False

            # Get gripper targets from hand trackers
            right_gripper_targets = right_hand_tracker.get_gripper_targets(RIGHT_GRIPPER_JOINTS)
            left_gripper_targets = left_hand_tracker.get_gripper_targets(LEFT_GRIPPER_JOINTS)

            # Get leg targets
            right_leg_targets = leg_tracker.right.get_targets()
            left_leg_targets = leg_tracker.left.get_targets()

            # Merge gripper targets into arm targets
            right_arm_targets = {**tracker.right.smoothed, **right_gripper_targets}
            left_arm_targets = {**tracker.left.smoothed, **left_gripper_targets}

            # Step physics (controls arms + grippers + waist + legs)
            controller.step(right_arm_targets, left_arm_targets, waist_target=waist_yaw_target,
                          right_leg_targets=right_leg_targets, left_leg_targets=left_leg_targets)
            viewer.sync()

            # Log CSV at ~30 Hz when recording is enabled
            if recorder.is_recording and (now - last_record_time >= 1.0 / 30.0):
                # Get raw leg angles for CSV
                raw_right_leg = leg_tracker.right.last_raw if hasattr(leg_tracker.right, 'last_raw') else None
                raw_left_leg = leg_tracker.left.last_raw if hasattr(leg_tracker.left, 'last_raw') else None
                recorder.log_frame(
                    last_world_landmarks,
                    tracker.right.last_raw,
                    tracker.left.last_raw,
                    tracker.right.smoothed,
                    tracker.left.smoothed,
                    tracker.right.tracking_active,
                    tracker.left.tracking_active,
                    right_gripper_targets=right_gripper_targets,
                    left_gripper_targets=left_gripper_targets,
                    right_closedness=right_hand_tracker.smoothed_closedness if right_hand_tracker.tracking_active else None,
                    left_closedness=left_hand_tracker.smoothed_closedness if left_hand_tracker.tracking_active else None,
                    right_hand_detected=right_hand_tracker.tracking_active,
                    left_hand_detected=left_hand_tracker.tracking_active,
                    right_open_cal=right_hand_tracker.open_cal,
                    right_fist_cal=right_hand_tracker.fist_cal,
                    left_open_cal=left_hand_tracker.open_cal,
                    left_fist_cal=left_hand_tracker.fist_cal,
                    waist_yaw_raw=waist_yaw_raw if waist_valid else None,
                    waist_yaw_target=waist_yaw_target,
                    waist_tracking_active=waist_tracker.tracking_active,
                    waist_neutral_offset=waist_tracker.neutral_offset,
                    raw_right_leg=raw_right_leg,
                    raw_left_leg=raw_left_leg,
                    targets_right_leg=right_leg_targets,
                    targets_left_leg=left_leg_targets,
                    tracking_right_leg_valid=leg_tracker.right.tracking_active,
                    tracking_left_leg_valid=leg_tracker.left.tracking_active,
                )
                last_record_time = now

            if now - last_print > 0.2:
                r_tag = "TRACKING" if tracker.right.tracking_active else "LOST"
                l_tag = "TRACKING" if tracker.left.tracking_active else "LOST"
                r_hand_tag = "DETECTED" if right_hand_tracker.tracking_active else "LOST"
                l_hand_tag = "DETECTED" if left_hand_tracker.tracking_active else "LOST"
                waist_tag = "TRACKING" if waist_tracker.tracking_active else "LOST"
                waist_yaw_deg = np.degrees(waist_yaw_target)
                r_leg_tag = "TRACKING" if leg_tracker.right.tracking_active else "LOST"
                l_leg_tag = "TRACKING" if leg_tracker.left.tracking_active else "LOST"
                r_act_hp = float(controller.data.qpos[controller.qpos_indices["right_hip_pitch_joint"]])
                r_act_hr = float(controller.data.qpos[controller.qpos_indices["right_hip_roll_joint"]])
                r_act_kn = float(controller.data.qpos[controller.qpos_indices["right_knee_joint"]])
                r_ctrl_hp = float(controller.data.ctrl[controller.actuator_ids["right_hip_pitch_joint"]])
                r_ctrl_kn = float(controller.data.ctrl[controller.actuator_ids["right_knee_joint"]])
                l_act_hp = float(controller.data.qpos[controller.qpos_indices["left_hip_pitch_joint"]])
                l_act_hr = float(controller.data.qpos[controller.qpos_indices["left_hip_roll_joint"]])
                l_act_kn = float(controller.data.qpos[controller.qpos_indices["left_knee_joint"]])
                l_ctrl_hp = float(controller.data.ctrl[controller.actuator_ids["left_hip_pitch_joint"]])
                l_ctrl_kn = float(controller.data.ctrl[controller.actuator_ids["left_knee_joint"]])
                with hud_lock:
                    live_fps = hud_state.get("fps", 0.0)
                    h_tag = "1/2" if hud_state.get("hand_every_2nd", False) else "1/1"
                    r_g_pct = hud_state.get("r_grip_pct", 0.0)
                    l_g_pct = hud_state.get("l_grip_pct", 0.0)
                    rl_rsn = hud_state.get("r_leg_reason", "NO_POSE")
                    ll_rsn = hud_state.get("l_leg_reason", "NO_POSE")

                # Build leg status string based on mode
                if current_leg_mode == "ik":
                    r_act_hip_yaw = float(controller.data.qpos[controller.qpos_indices["right_hip_yaw_joint"]])
                    r_act_ankle_pitch = float(controller.data.qpos[controller.qpos_indices["right_ankle_pitch_joint"]])
                    r_act_ankle_roll = float(controller.data.qpos[controller.qpos_indices["right_ankle_roll_joint"]])
                    l_act_hip_yaw = float(controller.data.qpos[controller.qpos_indices["left_hip_yaw_joint"]])
                    l_act_ankle_pitch = float(controller.data.qpos[controller.qpos_indices["left_ankle_pitch_joint"]])
                    l_act_ankle_roll = float(controller.data.qpos[controller.qpos_indices["left_ankle_roll_joint"]])
                    r_ctrl_hip_yaw = float(controller.data.ctrl[controller.actuator_ids["right_hip_yaw_joint"]])
                    r_ctrl_ankle_pitch = float(controller.data.ctrl[controller.actuator_ids["right_ankle_pitch_joint"]])
                    r_ctrl_ankle_roll = float(controller.data.ctrl[controller.actuator_ids["right_ankle_roll_joint"]])
                    l_ctrl_hip_yaw = float(controller.data.ctrl[controller.actuator_ids["left_hip_yaw_joint"]])
                    l_ctrl_ankle_pitch = float(controller.data.ctrl[controller.actuator_ids["left_ankle_pitch_joint"]])
                    l_ctrl_ankle_roll = float(controller.data.ctrl[controller.actuator_ids["left_ankle_roll_joint"]])
                    leg_str = (
                        f"RL:{'TRK' if leg_tracker.right.tracking_active else rl_rsn}"
                        f"(HP:{r_act_hp:+.2f} HR:{r_act_hr:+.2f} HY:{r_act_hip_yaw:+.2f} "
                        f"K:{r_act_kn:+.2f} AP:{r_act_ankle_pitch:+.2f} AR:{r_act_ankle_roll:+.2f}) "
                        f"LL:{'TRK' if leg_tracker.left.tracking_active else ll_rsn}"
                        f"(HP:{l_act_hp:+.2f} HR:{l_act_hr:+.2f} HY:{l_act_hip_yaw:+.2f} "
                        f"K:{l_act_kn:+.2f} AP:{l_act_ankle_pitch:+.2f} AR:{l_act_ankle_roll:+.2f})"
                    )
                else:
                    leg_str = (
                        f"RL:{'TRK' if leg_tracker.right.tracking_active else rl_rsn}"
                        f"({r_act_hp:+.2f},{r_act_kn:+.2f}|{r_ctrl_hp:+.0f}) "
                        f"LL:{'TRK' if leg_tracker.left.tracking_active else ll_rsn}"
                        f"({l_act_hp:+.2f},{l_act_kn:+.2f}|{l_ctrl_hp:+.0f})"
                    )

                print(
                    f"\r[FPS:{live_fps:4.1f} R:{r_tag[:3]} L:{l_tag[:3]} H:{r_g_pct:2.0f}/{l_g_pct:2.0f}% "
                    f"{leg_str} "
                    f"W:{(waist_tag[:3] if waist_enabled else 'LCK')}:{waist_yaw_deg:+.0f}d "
                    f"[{current_leg_mode.upper()}]   ",
                    end="",
                    flush=True,
                )
                last_print = now

            time.sleep(0.001)

    running = False
    if recorder.is_recording:
        recorder.stop()
    vision_t.join(timeout=1.5)
    print("\nDone!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CameraBot Part 2: Webcam pose + hand tracking -> MuJoCo G1 (bilateral arms + Dex1 grippers)")
    parser.add_argument("--record", action="store_true", help="Start CSV session recording immediately")
    parser.add_argument(
        "--pose-model",
        choices=["lite", "full", "heavy"],
        default=None,
        help="MediaPipe Pose Landmarker model variant (default: full / CAMERABOT_POSE_MODEL)",
    )
    parser.add_argument(
        "--leg-mode",
        choices=["direct", "ik"],
        default="direct",
        help="Leg tracking mode: 'direct' (landmark-to-joint mapping) or 'ik' (inverse kinematics with numerical solver)",
    )
    parser.add_argument(
        "--waist",
        action="store_true",
        help="Enable live waist yaw tracking at startup (default: locked neutral 0.0; toggle anytime with 'T')",
    )
    args = parser.parse_args()
    main(record_on_start=args.record, pose_model=args.pose_model, leg_mode=args.leg_mode, enable_waist=args.waist)
