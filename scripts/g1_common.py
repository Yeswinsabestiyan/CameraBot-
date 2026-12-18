"""
Shared constants, MuJoCo G1 controller, 3D pose-to-joint mapping, and calibration utilities
for CameraBot Part 1.
"""
import copy
import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

import mujoco
import numpy as np

# IK solver availability - checked lazily to avoid circular imports
_IK_AVAILABLE = None
_IK_IMPORT_ERROR = None


def _raise_ik_unavailable(*args, **kwargs):
    detail = f": {_IK_IMPORT_ERROR}" if _IK_IMPORT_ERROR else ""
    raise RuntimeError(f"IK solver not available{detail}")


def _assign_ik_stubs():
    global LegProportions, LegIKSolver
    global solve_leg_ik_numerical, forward_kinematics_leg, forward_kinematics_leg_full
    global estimate_leg_proportions_from_landmarks, compute_ik_leg_targets
    global get_ik_joint_names, get_direct_joint_names
    global mediapipe_to_robot_point, apply_waist_yaw_compensation
    LegProportions = None
    LegIKSolver = None
    solve_leg_ik_numerical = _raise_ik_unavailable
    forward_kinematics_leg = _raise_ik_unavailable
    forward_kinematics_leg_full = _raise_ik_unavailable
    estimate_leg_proportions_from_landmarks = _raise_ik_unavailable
    compute_ik_leg_targets = _raise_ik_unavailable
    get_ik_joint_names = _raise_ik_unavailable
    get_direct_joint_names = _raise_ik_unavailable
    mediapipe_to_robot_point = _raise_ik_unavailable
    apply_waist_yaw_compensation = _raise_ik_unavailable


def _check_ik_available():
    """Lazily check if IK solver is available (avoids circular import with g1_ik_solver)."""
    global _IK_AVAILABLE, _IK_IMPORT_ERROR
    global LegProportions, LegIKSolver
    global solve_leg_ik_numerical, forward_kinematics_leg, forward_kinematics_leg_full
    global estimate_leg_proportions_from_landmarks, compute_ik_leg_targets
    global get_ik_joint_names, get_direct_joint_names
    global mediapipe_to_robot_point, apply_waist_yaw_compensation
    if _IK_AVAILABLE is not None:
        return _IK_AVAILABLE
    try:
        from g1_ik_solver import (
            LegProportions as _LegProportions,
            LegIKSolver as _LegIKSolver,
            solve_leg_ik_numerical as _solve_leg_ik_numerical,
            forward_kinematics_leg as _forward_kinematics_leg,
            forward_kinematics_leg_full as _forward_kinematics_leg_full,
            estimate_leg_proportions_from_landmarks as _estimate_leg_proportions_from_landmarks,
            compute_ik_leg_targets as _compute_ik_leg_targets,
            get_ik_joint_names as _get_ik_joint_names,
            get_direct_joint_names as _get_direct_joint_names,
            mediapipe_to_robot_point as _mediapipe_to_robot_point,
            apply_waist_yaw_compensation as _apply_waist_yaw_compensation,
        )
        LegProportions = _LegProportions
        LegIKSolver = _LegIKSolver
        solve_leg_ik_numerical = _solve_leg_ik_numerical
        forward_kinematics_leg = _forward_kinematics_leg
        forward_kinematics_leg_full = _forward_kinematics_leg_full
        estimate_leg_proportions_from_landmarks = _estimate_leg_proportions_from_landmarks
        compute_ik_leg_targets = _compute_ik_leg_targets
        get_ik_joint_names = _get_ik_joint_names
        get_direct_joint_names = _get_direct_joint_names
        mediapipe_to_robot_point = _mediapipe_to_robot_point
        apply_waist_yaw_compensation = _apply_waist_yaw_compensation
        _IK_AVAILABLE = True
        _IK_IMPORT_ERROR = None
        return True
    except Exception as _exc:
        _IK_AVAILABLE = False
        _IK_IMPORT_ERROR = f"Failed to import g1_ik_solver: {_exc}"
        _assign_ik_stubs()
        return False


# Stubs for type checking / uninitialized fallback (replaced when _check_ik_available() succeeds)
LegProportions = None
LegIKSolver = None
solve_leg_ik_numerical = _raise_ik_unavailable
forward_kinematics_leg = _raise_ik_unavailable
forward_kinematics_leg_full = _raise_ik_unavailable
estimate_leg_proportions_from_landmarks = _raise_ik_unavailable
compute_ik_leg_targets = _raise_ik_unavailable
get_ik_joint_names = _raise_ik_unavailable
get_direct_joint_names = _raise_ik_unavailable
mediapipe_to_robot_point = _raise_ik_unavailable
apply_waist_yaw_compensation = _raise_ik_unavailable

# ===================== PROJECT PATHS =====================
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
MODEL_PATH = os.path.join(PROJECT_ROOT, "assets", "g1_23dof.xml")
MEDIAPIPE_MODEL_PATH = None  # Initialized via get_pose_model_config() below
CALIBRATION_FILE = os.path.join(PROJECT_ROOT, "config", "neutral_pose.json")
RECORDINGS_DIR = os.path.join(PROJECT_ROOT, "recordings")

POSE_LANDMARKER_MODELS = {
    "lite": {
        "filename": "pose_landmarker_lite.task",
        "url": (
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
        ),
    },
    "full": {
        "filename": "pose_landmarker_full.task",
        "url": (
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
        ),
    },
    "heavy": {
        "filename": "pose_landmarker_heavy.task",
        "url": (
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
        ),
    },
}


def get_pose_model_config(model_variant=None):
    """Return (variant, model_path, model_url) for lite/full/heavy Pose Landmarker models."""
    raw = model_variant if model_variant is not None else os.environ.get("CAMERABOT_POSE_MODEL", "full")
    variant = str(raw).strip().lower()
    if variant not in POSE_LANDMARKER_MODELS:
        raise ValueError(
            f"Unsupported pose model variant '{raw}'. Valid options: {sorted(POSE_LANDMARKER_MODELS)}"
        )
    spec = POSE_LANDMARKER_MODELS[variant]
    return variant, os.path.join(SCRIPTS_DIR, spec["filename"]), spec["url"]


_env_pose_variant = os.environ.get("CAMERABOT_POSE_MODEL", "full").strip().lower()
DEFAULT_POSE_MODEL_VARIANT = _env_pose_variant if _env_pose_variant in POSE_LANDMARKER_MODELS else "full"
DEFAULT_POSE_MODEL_VARIANT, MEDIAPIPE_MODEL_PATH, MEDIAPIPE_MODEL_URL = get_pose_model_config(
    DEFAULT_POSE_MODEL_VARIANT
)

# ===================== MEDIAPIPE LANDMARK INDICES =====================
# Because the webcam frame is horizontally mirrored (cv2.flip(frame, 1)),
# the user's real right arm appears on the right half of the image and is
# detected by MediaPipe under anatomical-left indices 11, 13, 15.
RIGHT_SHOULDER = 11
RIGHT_ELBOW = 13
RIGHT_WRIST = 15
LEFT_SHOULDER = 12
LEFT_ELBOW = 14
LEFT_WRIST = 16

# Lower-body landmarks (MediaPipe Pose 33 landmarks)
# In horizontally mirrored webcam frame (cv2.flip(frame, 1)), matching RIGHT_SHOULDER=11 / LEFT_SHOULDER=12:
#   landmarks 23, 25, 27 = user's RIGHT hip, knee, ankle (right half of mirrored image)
#   landmarks 24, 26, 28 = user's LEFT hip, knee, ankle (left half of mirrored image)
RIGHT_HIP = 23
RIGHT_KNEE = 25
RIGHT_ANKLE = 27
LEFT_HIP = 24
LEFT_KNEE = 26
LEFT_ANKLE = 28

# MediaPipe Hand Landmarker landmark indices (21 landmarks per hand)
# Wrist = 0, Thumb tip = 4, Index tip = 8, Middle tip = 12, Ring tip = 16, Pinky tip = 20
HAND_WRIST = 0
HAND_THUMB_TIP = 4
HAND_INDEX_TIP = 8
HAND_MIDDLE_TIP = 12
HAND_RING_TIP = 16
HAND_PINKY_TIP = 20
HAND_THUMB_CMC = 1  # Carpometacarpal joint (palm base)
HAND_INDEX_MCP = 5  # Metacarpophalangeal joint
HAND_MIDDLE_MCP = 9
HAND_RING_MCP = 13
HAND_PINKY_MCP = 17

MIN_VECTOR_NORM = 1e-4

# ===================== HAND TRACKING CONSTANTS =====================
# Hand model path and URL
HAND_LANDMARKER_MODEL_PATH = os.path.join(SCRIPTS_DIR, "hand_landmarker.task")
HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# Hand closedness calibration defaults
DEFAULT_HAND_CALIBRATION = {
    "right_open": 0.15,
    "right_fist": 0.85,
    "left_open": 0.15,
    "left_fist": 0.85,
}
HAND_CALIBRATION_FILE = os.path.join(PROJECT_ROOT, "config", "hand_calibration.json")

# Waist calibration defaults
DEFAULT_WAIST_CALIBRATION = {"neutral_waist_yaw": 0.0}
WAIST_CALIBRATION_FILE = os.path.join(PROJECT_ROOT, "config", "waist_calibration.json")

# Leg neutral positions (matching SAFE_STANDING_POSE)
LEG_NEUTRAL_HIP_PITCH = 0.0
LEG_NEUTRAL_HIP_ROLL = 0.0
LEG_NEUTRAL_HIP_YAW = 0.0
LEG_NEUTRAL_KNEE = 0.0
LEG_NEUTRAL_ANKLE_PITCH = 0.0
LEG_NEUTRAL_ANKLE_ROLL = 0.0

# Leg calibration defaults (neutral standing pose - legs straight, hip pitch/roll at 0)
DEFAULT_LEG_CALIBRATION = {
    "right_hip_pitch_joint": LEG_NEUTRAL_HIP_PITCH,
    "right_hip_roll_joint": LEG_NEUTRAL_HIP_ROLL,
    "left_hip_pitch_joint": LEG_NEUTRAL_HIP_PITCH,
    "left_hip_roll_joint": LEG_NEUTRAL_HIP_ROLL,
}
LEG_CALIBRATION_FILE = os.path.join(PROJECT_ROOT, "config", "leg_calibration.json")

# ===================== G1 JOINT DEFINITIONS =====================
RIGHT_ARM_JOINTS = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
]

LEFT_ARM_JOINTS = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
]

# Dex1 gripper joints (prismatic, slide type, 41mm stroke per finger)
# Names match the MJCF model (assets/g1_23dof.xml)
RIGHT_GRIPPER_JOINTS = [
    "right_dex1_finger_joint_1",
    "right_dex1_finger_joint_2",
]

LEFT_GRIPPER_JOINTS = [
    "left_dex1_finger_joint_1",
    "left_dex1_finger_joint_2",
]

# All right-side controllable joints (arm + gripper)
RIGHT_CONTROL_JOINTS = RIGHT_ARM_JOINTS + RIGHT_GRIPPER_JOINTS

# All left-side controllable joints (arm + gripper)
LEFT_CONTROL_JOINTS = LEFT_ARM_JOINTS + LEFT_GRIPPER_JOINTS

# All controllable joints (both arms + grippers)
ALL_CONTROL_JOINTS = RIGHT_CONTROL_JOINTS + LEFT_CONTROL_JOINTS

# Waist yaw joint
WAIST_YAW_JOINT = "waist_yaw_joint"

# ===================== LOWER-BODY JOINT DEFINITIONS =====================
# Lower-body joints (12 DOF - 6 per leg) from g1_23dof.xml
RIGHT_LEG_JOINTS = [
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]

LEFT_LEG_JOINTS = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
]

ALL_LEG_JOINTS = RIGHT_LEG_JOINTS + LEFT_LEG_JOINTS

# Waist tracking constants
WAIST_YAW_LIMIT = 1.0          # Conservative limit (MJCF allows ±2.618)
WAIST_DEADBAND = 0.05          # rad (~3 deg)
WAIST_EMA_ALPHA = 0.25         # Smoothing factor
WAIST_MAX_SPEED = 2.0          # rad/s maximum angular speed

# ===================== LEG TRACKING CONSTANTS =====================
# Conservative software limits (MJCF ranges are wider)
# Hip pitch: -2.53 to 2.88 (left), -2.53 to 2.88 (right) -> use ±1.0 for tracking
# Hip roll: -0.52 to 2.97 (left), -2.97 to 0.52 (right) -> use ±0.5 for tracking
# Hip yaw: ±2.76 -> keep at 0.0 (neutral) for now
# Knee: -0.087 to 2.88 -> use 0.0 to 2.5 for tracking (no hyperextension)
# Ankle pitch: -0.87 to 0.52 -> keep at 0.0 (neutral) for now
# Ankle roll: ±0.26 -> keep at 0.0 (neutral) for now

LEG_HIP_PITCH_LIMIT = 1.0          # Conservative tracking limit
LEG_HIP_ROLL_LIMIT = 0.5           # Conservative tracking limit
LEG_KNEE_LIMIT = 2.5               # Max knee flexion for tracking
LEG_DEADBAND = 0.03                # rad (~1.7 deg)
LEG_EMA_ALPHA = 0.2                # Slightly slower smoothing for stability
LEG_MAX_SPEED = 3.0                # rad/s maximum angular speed
# Leg gating (desk webcams rarely see legs; MediaPipe hallucinates hip/knee/ankle when they are hidden)
LEG_MIN_VISIBILITY = 0.55          # hip & knee visibility threshold (rejects half-visible desk guesses <= 0.5)
LEG_ANKLE_MIN_VISIBILITY = 0.40    # ankles score lower at standing distance; still require in-frame bounds
LEG_FRAME_MARGIN = 0.015           # hip/knee/ankle must be inside the image by this fraction
LEG_VALID_FRAMES = 3               # consecutive valid frames required before an inactive leg starts tracking
LEG_RETURN_DELAY_SEC = 2.0         # after this long without tracking, ease the leg back to standing
LEG_RETURN_SPEED = 1.0             # rad/s speed of the return to standing

# Resume ramp constants (shared with arm/waist tracking in pose_to_mujoco.py)
RESUME_RAMP_FRAMES = 25            # Frames to ramp up smoothing after tracking loss
BASE_SMOOTHING_ALPHA = 0.25        # Legacy base smoothing factor for resume ramp

# ===================== LEG GEOMETRY (from g1_23dof.xml zero-pose FK) =====================
# Joint positions in robot frame (pelvis at origin) when all joints = 0
# Left leg
L_HIP_PITCH_POS = np.array([0.0, 0.064452, -0.1027])
L_HIP_ROLL_POS = np.array([0.0, 0.116452, -0.133165])
L_HIP_YAW_POS = np.array([0.025001, 0.116452, -0.257285])
L_KNEE_POS = np.array([-0.053272, 0.118601, -0.434625])
L_ANKLE_PITCH_POS = np.array([-0.053272, 0.118601, -0.734635])
L_ANKLE_ROLL_POS = np.array([-0.053272, 0.118601, -0.752193])

# Right leg (mirror Y)
R_HIP_PITCH_POS = np.array([0.0, -0.064452, -0.1027])
R_HIP_ROLL_POS = np.array([0.0, -0.116452, -0.133165])
R_HIP_YAW_POS = np.array([0.025001, -0.116452, -0.257285])
R_KNEE_POS = np.array([-0.053272, -0.118601, -0.434625])
R_ANKLE_PITCH_POS = np.array([-0.053272, -0.118601, -0.734635])
R_ANKLE_ROLL_POS = np.array([-0.053272, -0.118601, -0.752193])

# Effective link lengths for IK
HIP_TO_KNEE_LEN = float(np.linalg.norm(L_KNEE_POS - L_HIP_PITCH_POS))      # ~0.381m
KNEE_TO_ANKLE_LEN = float(np.linalg.norm(L_ANKLE_ROLL_POS - L_KNEE_POS))   # ~0.318m

# Neutral foot positions (ankle_roll joint at zero pose)
NEUTRAL_FOOT_LEFT = L_ANKLE_ROLL_POS.copy()
NEUTRAL_FOOT_RIGHT = R_ANKLE_ROLL_POS.copy()

# Configurable One Euro Filter defaults (Casiez et al., CHI 2012)
LANDMARK_ONE_EURO_MIN_CUTOFF = 1.5   # Hz for 3D pose world landmarks (meters)
LANDMARK_ONE_EURO_BETA = 8.0         # Speed responsiveness factor for 3D landmarks
LANDMARK_ONE_EURO_D_CUTOFF = 1.0     # Hz derivative low-pass cutoff
ARM_ONE_EURO_MIN_CUTOFF = 1.2        # Hz for arm joint targets (radians)
ARM_ONE_EURO_BETA = 3.0              # Speed responsiveness factor for arm joints
ARM_ONE_EURO_D_CUTOFF = 1.0          # Hz derivative low-pass cutoff

# In g1_23dof.xml, at right_elbow_joint == 0.0 the forearm points forward (+X)
# at an interior angle of ~100.6 deg (1.756 rad) from the upper arm.
# Straightening the arm (interior angle == pi) corresponds to right_elbow_joint ~= +1.386 rad,
# while a natural relaxed hanging elbow (~172 deg) is ~+1.25 rad.
ELBOW_STRAIGHT_OFFSET = 1.756
G1_NEUTRAL_RIGHT_ELBOW = 1.25

DEFAULT_RIGHT_ARM_HANGING = {
    "right_shoulder_pitch_joint": 0.0,
    "right_shoulder_roll_joint": 0.0,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": G1_NEUTRAL_RIGHT_ELBOW,
    "right_wrist_roll_joint": 0.0,
}

DEFAULT_LEFT_ARM_HANGING = {
    "left_shoulder_pitch_joint": 0.0,
    "left_shoulder_roll_joint": 0.0,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": G1_NEUTRAL_RIGHT_ELBOW,
    "left_wrist_roll_joint": 0.0,
}

# Natural standing hold for the left arm when single-arm callers omit left_arm_targets.
DEFAULT_LEFT_ARM_STANDING = {
    "left_shoulder_pitch_joint": 0.0,
    "left_shoulder_roll_joint": 0.15,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": G1_NEUTRAL_RIGHT_ELBOW,
    "left_wrist_roll_joint": 0.0,
}

# Dex1 gripper default positions matching MJCF joint limits
# Joint range from MJCF: range="-0.02 0.0245" (41mm stroke = 0.0445m total, centered near 0)
GRIPPER_OPEN_POS = 0.0245   # Max extension (joint limit)
GRIPPER_CLOSED_POS = -0.02  # Max closure (joint limit)

DEFAULT_RIGHT_GRIPPER = {
    "right_dex1_finger_joint_1": GRIPPER_OPEN_POS,
    "right_dex1_finger_joint_2": GRIPPER_OPEN_POS,
}

DEFAULT_LEFT_GRIPPER = {
    "left_dex1_finger_joint_1": GRIPPER_OPEN_POS,
    "left_dex1_finger_joint_2": GRIPPER_OPEN_POS,
}

# Safe standing pose for all non-tracked joints (12 leg, 1 waist).
# Legs at 0.0 place foot contact spheres ~1.1 mm above floor (z = 0) with zero collision.
# Arm joints are NOT included here - they are actively controlled via apply_controls().
SAFE_STANDING_POSE = {
    "left_hip_pitch_joint": 0.0,
    "left_hip_roll_joint": 0.0,
    "left_hip_yaw_joint": 0.0,
    "left_knee_joint": 0.0,
    "left_ankle_pitch_joint": 0.0,
    "left_ankle_roll_joint": 0.0,
    "right_hip_pitch_joint": 0.0,
    "right_hip_roll_joint": 0.0,
    "right_hip_yaw_joint": 0.0,
    "right_knee_joint": 0.0,
    "right_ankle_pitch_joint": 0.0,
    "right_ankle_roll_joint": 0.0,
    "waist_yaw_joint": 0.0,
}

# Include both grippers in standing pose (open by default) - they are stabilized, not actively tracked
SAFE_STANDING_POSE.update(DEFAULT_RIGHT_GRIPPER)
SAFE_STANDING_POSE.update(DEFAULT_LEFT_GRIPPER)

RIGHT_ARM_KP = {
    "right_shoulder_pitch_joint": 200.0,
    "right_shoulder_roll_joint": 200.0,
    "right_shoulder_yaw_joint": 150.0,
    "right_elbow_joint": 200.0,
    "right_wrist_roll_joint": 25.0,
}
RIGHT_ARM_KD = {
    "right_shoulder_pitch_joint": 20.0,
    "right_shoulder_roll_joint": 20.0,
    "right_shoulder_yaw_joint": 15.0,
    "right_elbow_joint": 20.0,
    "right_wrist_roll_joint": 1.0,
}

LEFT_ARM_KP = {
    "left_shoulder_pitch_joint": 200.0,
    "left_shoulder_roll_joint": 200.0,
    "left_shoulder_yaw_joint": 150.0,
    "left_elbow_joint": 200.0,
    "left_wrist_roll_joint": 25.0,
}
LEFT_ARM_KD = {
    "left_shoulder_pitch_joint": 20.0,
    "left_shoulder_roll_joint": 20.0,
    "left_shoulder_yaw_joint": 15.0,
    "left_elbow_joint": 20.0,
    "left_wrist_roll_joint": 1.0,
}

# Dex1 gripper PD gains (force control for prismatic joints, ±20N force limit from MJCF)
# Conservative gains to avoid force saturation and oscillation
RIGHT_GRIPPER_KP = {
    "right_dex1_finger_joint_1": 200.0,
    "right_dex1_finger_joint_2": 200.0,
}
RIGHT_GRIPPER_KD = {
    "right_dex1_finger_joint_1": 10.0,
    "right_dex1_finger_joint_2": 10.0,
}

LEFT_GRIPPER_KP = {
    "left_dex1_finger_joint_1": 200.0,
    "left_dex1_finger_joint_2": 200.0,
}
LEFT_GRIPPER_KD = {
    "left_dex1_finger_joint_1": 10.0,
    "left_dex1_finger_joint_2": 10.0,
}

# Combined control gains for all right-side joints
RIGHT_CONTROL_KP = {**RIGHT_ARM_KP, **RIGHT_GRIPPER_KP}
RIGHT_CONTROL_KD = {**RIGHT_ARM_KD, **RIGHT_GRIPPER_KD}

# Combined control gains for all left-side joints
LEFT_CONTROL_KP = {**LEFT_ARM_KP, **LEFT_GRIPPER_KP}
LEFT_CONTROL_KD = {**LEFT_ARM_KD, **LEFT_GRIPPER_KD}

STABILIZED_KP = {
    "left_hip_pitch_joint": 200.0,
    "left_hip_roll_joint": 200.0,
    "left_hip_yaw_joint": 200.0,
    "left_knee_joint": 250.0,
    "left_ankle_pitch_joint": 100.0,
    "left_ankle_roll_joint": 100.0,
    "right_hip_pitch_joint": 200.0,
    "right_hip_roll_joint": 200.0,
    "right_hip_yaw_joint": 200.0,
    "right_knee_joint": 250.0,
    "right_ankle_pitch_joint": 100.0,
    "right_ankle_roll_joint": 100.0,
    "waist_yaw_joint": 200.0,
    "left_shoulder_pitch_joint": 150.0,
    "left_shoulder_roll_joint": 150.0,
    "left_shoulder_yaw_joint": 100.0,
    "left_elbow_joint": 150.0,
    "left_wrist_roll_joint": 100.0,
}
STABILIZED_KD = {
    "left_hip_pitch_joint": 20.0,
    "left_hip_roll_joint": 20.0,
    "left_hip_yaw_joint": 20.0,
    "left_knee_joint": 25.0,
    "left_ankle_pitch_joint": 10.0,
    "left_ankle_roll_joint": 10.0,
    "right_hip_pitch_joint": 20.0,
    "right_hip_roll_joint": 20.0,
    "right_hip_yaw_joint": 20.0,
    "right_knee_joint": 25.0,
    "right_ankle_pitch_joint": 10.0,
    "right_ankle_roll_joint": 10.0,
    "waist_yaw_joint": 20.0,
    "left_shoulder_pitch_joint": 15.0,
    "left_shoulder_roll_joint": 15.0,
    "left_shoulder_yaw_joint": 10.0,
    "left_elbow_joint": 15.0,
    "left_wrist_roll_joint": 10.0,
}

DEFAULT_CALIBRATION_OFFSETS = {name: 0.0 for name in ALL_CONTROL_JOINTS}


def _resolve_pose_model_url(model_path, model_variant=None):
    """Resolve matching MediaPipe download URL from explicit variant or filename."""
    if model_variant is not None:
        _, _, url = get_pose_model_config(model_variant)
        return url
    basename = os.path.basename(model_path).lower()
    for spec in POSE_LANDMARKER_MODELS.values():
        if spec["filename"].lower() == basename:
            return spec["url"]
    return MEDIAPIPE_MODEL_URL


def ensure_pose_landmarker_model(model_path=None, model_variant=None):
    """Return absolute path to the MediaPipe pose landmarker model, downloading if missing."""
    if model_path is None:
        _, model_path, download_url = get_pose_model_config(model_variant)
    else:
        download_url = _resolve_pose_model_url(model_path, model_variant=model_variant)

    abs_path = os.path.abspath(model_path)
    if os.path.exists(abs_path) and os.path.getsize(abs_path) > 0:
        return abs_path

    tmp_path = f"{abs_path}.tmp"
    try:
        parent_dir = os.path.dirname(abs_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        print(f"Downloading MediaPipe model to: {abs_path}")
        urllib.request.urlretrieve(download_url, tmp_path)
        if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) == 0:
            raise RuntimeError("Downloaded model file is empty.")
        os.replace(tmp_path, abs_path)
        print("MediaPipe model downloaded.")
        return abs_path
    except Exception as exc:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise RuntimeError(
            f"MediaPipe pose model unavailable at '{abs_path}' and download failed: {exc}"
        ) from exc


def ensure_hand_landmarker_model(model_path=HAND_LANDMARKER_MODEL_PATH):
    """Return absolute path to the MediaPipe hand landmarker model, downloading if missing."""
    abs_path = os.path.abspath(model_path)
    if os.path.exists(abs_path) and os.path.getsize(abs_path) > 0:
        return abs_path

    tmp_path = f"{abs_path}.tmp"
    try:
        parent_dir = os.path.dirname(abs_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        print(f"Downloading MediaPipe hand model to: {abs_path}")
        urllib.request.urlretrieve(HAND_LANDMARKER_MODEL_URL, tmp_path)
        if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) == 0:
            raise RuntimeError("Downloaded hand model file is empty.")
        os.replace(tmp_path, abs_path)
        print("MediaPipe hand model downloaded.")
        return abs_path
    except Exception as exc:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise RuntimeError(
            f"MediaPipe hand model unavailable at '{abs_path}' and download failed: {exc}"
        ) from exc


def calculate_hand_closedness(hand_landmarks):
    """
    Calculate normalized hand closedness from MediaPipe hand landmarks.

    Uses fingertip-to-wrist distances relative to palm size (MCP-to-wrist).
    Returns value in [0, 1] where 0 = fully open, 1 = fully closed (fist).

    Normalized to be stable across different camera distances.
    """
    if hand_landmarks is None or len(hand_landmarks) < 21:
        return None

    # Get wrist position
    wrist = np.array([hand_landmarks[HAND_WRIST].x, hand_landmarks[HAND_WRIST].y, hand_landmarks[HAND_WRIST].z])

    # Get MCP positions (palm size reference)
    mcps = np.array([
        [hand_landmarks[HAND_INDEX_MCP].x, hand_landmarks[HAND_INDEX_MCP].y, hand_landmarks[HAND_INDEX_MCP].z],
        [hand_landmarks[HAND_MIDDLE_MCP].x, hand_landmarks[HAND_MIDDLE_MCP].y, hand_landmarks[HAND_MIDDLE_MCP].z],
        [hand_landmarks[HAND_RING_MCP].x, hand_landmarks[HAND_RING_MCP].y, hand_landmarks[HAND_RING_MCP].z],
        [hand_landmarks[HAND_PINKY_MCP].x, hand_landmarks[HAND_PINKY_MCP].y, hand_landmarks[HAND_PINKY_MCP].z],
    ])

    # Get fingertip positions
    tips = np.array([
        [hand_landmarks[HAND_THUMB_TIP].x, hand_landmarks[HAND_THUMB_TIP].y, hand_landmarks[HAND_THUMB_TIP].z],
        [hand_landmarks[HAND_INDEX_TIP].x, hand_landmarks[HAND_INDEX_TIP].y, hand_landmarks[HAND_INDEX_TIP].z],
        [hand_landmarks[HAND_MIDDLE_TIP].x, hand_landmarks[HAND_MIDDLE_TIP].y, hand_landmarks[HAND_MIDDLE_TIP].z],
        [hand_landmarks[HAND_RING_TIP].x, hand_landmarks[HAND_RING_TIP].y, hand_landmarks[HAND_RING_TIP].z],
        [hand_landmarks[HAND_PINKY_TIP].x, hand_landmarks[HAND_PINKY_TIP].y, hand_landmarks[HAND_PINKY_TIP].z],
    ])

    # Calculate palm size (average MCP-to-wrist distance)
    palm_distances = np.linalg.norm(mcps - wrist, axis=1)
    palm_size = float(np.mean(palm_distances))

    if palm_size < MIN_VECTOR_NORM:
        return None

    # Calculate fingertip-to-wrist distances normalized by palm size.
    # On a real human hand:
    #   - Open hand: mean(tip / palm) is ~1.75 - 2.0
    #   - Closed fist: fingers curl onto palm, mean(tip / palm) is ~0.75 - 0.95
    tip_distances = np.linalg.norm(tips - wrist, axis=1)
    mean_ratio = float(np.mean(tip_distances / palm_size))

    open_ratio = 1.90
    fist_ratio = 0.75
    closedness = (open_ratio - mean_ratio) / (open_ratio - fist_ratio)

    # Clamp to [0, 1]
    return float(np.clip(closedness, 0.0, 1.0))


def map_closedness_to_gripper(closedness, open_cal, fist_cal):
    """
    Map normalized closedness [0, 1] to gripper joint position.

    Uses calibration values: open_cal = closedness at open hand, fist_cal = closedness at fist.
    Returns position in [GRIPPER_CLOSED_POS, GRIPPER_OPEN_POS].

    Low closedness (open hand) -> GRIPPER_OPEN_POS (positive)
    High closedness (fist) -> GRIPPER_CLOSED_POS (negative)
    """
    if closedness is None or open_cal is None or fist_cal is None:
        return GRIPPER_OPEN_POS

    # Normalize closedness to [0, 1] based on calibration
    if fist_cal <= open_cal:
        # Invalid calibration, default to open
        return GRIPPER_OPEN_POS

    norm_closedness = (closedness - open_cal) / (fist_cal - open_cal)
    norm_closedness = float(np.clip(norm_closedness, 0.0, 1.0))

    # Map to gripper range: norm_closedness=0 -> OPEN, norm_closedness=1 -> CLOSED
    return float(GRIPPER_OPEN_POS + norm_closedness * (GRIPPER_CLOSED_POS - GRIPPER_OPEN_POS))


def load_hand_calibration(calibration_file=HAND_CALIBRATION_FILE):
    """Load hand closedness calibration from JSON."""
    defaults = dict(DEFAULT_HAND_CALIBRATION)
    if not os.path.exists(calibration_file):
        print(f"[HAND CALIBRATION] No calibration file at {calibration_file}; using defaults.")
        return defaults

    try:
        with open(calibration_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("Calibration JSON root must be an object/dict")

        for key in DEFAULT_HAND_CALIBRATION:
            if key in data:
                val = float(data[key])
                if not np.isfinite(val):
                    raise ValueError(f"Non-finite value for {key}: {val}")
                defaults[key] = val

        print(f"[HAND CALIBRATION] Loaded from {calibration_file}")
        for key, val in defaults.items():
            print(f"  {key}: {val:.3f}")
        return defaults
    except Exception as exc:
        print(f"[HAND CALIBRATION] Invalid file at {calibration_file} ({exc}); using defaults.")
        return dict(DEFAULT_HAND_CALIBRATION)


def save_hand_calibration(calibration, calibration_file=HAND_CALIBRATION_FILE):
    """Save hand closedness calibration to JSON."""
    clean_cal = dict(DEFAULT_HAND_CALIBRATION)
    for key in DEFAULT_HAND_CALIBRATION:
        val = float(calibration.get(key, DEFAULT_HAND_CALIBRATION[key]))
        if not np.isfinite(val):
            print(f"[HAND CALIBRATION] Failed to save: non-finite value for {key}")
            return False
        clean_cal[key] = val

    try:
        abs_file = os.path.abspath(calibration_file)
        os.makedirs(os.path.dirname(abs_file), exist_ok=True)
        with open(abs_file, "w", encoding="utf-8") as f:
            json.dump(clean_cal, f, indent=2)
        print(f"[HAND CALIBRATION] Saved to {abs_file}")
        for key, val in clean_cal.items():
            print(f"  {key}: {val:.3f}")
        return True
    except Exception as exc:
        print(f"[HAND CALIBRATION] Failed to save: {exc}")
        return False


# ===================== WAIST TRACKING =====================
def normalize_angle(angle):
    """Normalize angle to [-pi, pi]."""
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def compute_waist_yaw_from_landmarks(world_landmarks, min_visibility=0.5):
    """
    Compute waist yaw angle from shoulder landmarks only in the horizontal (X-Z) plane.

    Uses MediaPipe world landmarks (3D coordinates in meters) with the following indices:
    - RIGHT_SHOULDER (11) - user's right shoulder
    - LEFT_SHOULDER (12) - user's left shoulder

    The waist yaw is calculated as the angle of the shoulder line (left to right shoulder)
    projected onto the X-Z plane (horizontal plane). This assumes the pelvis faces the
    camera and the shoulder line angle indicates torso rotation in the horizontal plane.

    Returns:
        Waist yaw angle in radians (positive = counter-clockwise when viewed from above,
        matching MuJoCo waist_yaw_joint convention: +Z up, positive = torso rotated left),
        or None if landmarks are invalid or below visibility threshold.
    """
    if world_landmarks is None or len(world_landmarks) < 33:
        return None

    # Get shoulder landmarks only
    # Note: webcam frame is horizontally mirrored (cv2.flip(frame, 1)):
    #   landmark 11 = user's right shoulder, landmark 12 = user's left shoulder
    lm_r_shoulder = world_landmarks[RIGHT_SHOULDER]   # 11
    lm_l_shoulder = world_landmarks[LEFT_SHOULDER]    # 12

    # Check visibility for both shoulders
    for lm in (lm_r_shoulder, lm_l_shoulder):
        vis = getattr(lm, "visibility", None)
        if vis is None or not np.isfinite(vis) or vis < min_visibility:
            return None
        if lm.x is None or lm.y is None or lm.z is None:
            return None
        if not (np.isfinite(lm.x) and np.isfinite(lm.y) and np.isfinite(lm.z)):
            return None

    # Vector from left shoulder to right shoulder (user's right = +X_mp at neutral)
    # In mirrored MediaPipe world frame:
    #   +x_mp: user's right side, +y_mp: down, -z_mp: forward toward camera (+z_mp away)
    shoulder_vec = np.array([
        lm_r_shoulder.x - lm_l_shoulder.x,
        lm_r_shoulder.y - lm_l_shoulder.y,
        lm_r_shoulder.z - lm_l_shoulder.z,
    ], dtype=float)

    # Check for near-zero vector in horizontal X-Z plane
    shoulder_norm = float(np.linalg.norm([shoulder_vec[0], shoulder_vec[2]]))
    if shoulder_norm < MIN_VECTOR_NORM:
        return None

    # Calculate shoulder line angle in X-Z plane
    # atan2(-vec_z, vec_x) gives positive yaw for left turn (user turns left),
    # negative yaw for right turn (user turns right)
    # This matches MuJoCo waist_yaw_joint: +Z up, positive = torso rotated left (CCW)
    shoulder_angle = float(np.arctan2(-shoulder_vec[2], shoulder_vec[0]))

    # Return the shoulder angle directly (no hip subtraction for shoulder-only tracking)
    return normalize_angle(shoulder_angle)


def load_waist_calibration(calibration_file=WAIST_CALIBRATION_FILE):
    """Load waist neutral pose calibration from JSON."""
    defaults = dict(DEFAULT_WAIST_CALIBRATION)
    if not os.path.exists(calibration_file):
        print(f"[WAIST CALIBRATION] No calibration file at {calibration_file}; using defaults.")
        return defaults

    try:
        with open(calibration_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("Calibration JSON root must be an object/dict")

        for key in DEFAULT_WAIST_CALIBRATION:
            if key in data:
                val = float(data[key])
                if not np.isfinite(val):
                    raise ValueError(f"Non-finite value for {key}: {val}")
                defaults[key] = val

        print(f"[WAIST CALIBRATION] Loaded from {calibration_file}")
        for key, val in defaults.items():
            print(f"  {key}: {val:+.3f} rad ({np.degrees(val):+.1f} deg)")
        return defaults
    except Exception as exc:
        print(f"[WAIST CALIBRATION] Invalid file at {calibration_file} ({exc}); using defaults.")
        return dict(DEFAULT_WAIST_CALIBRATION)


def save_waist_calibration(calibration, calibration_file=WAIST_CALIBRATION_FILE):
    """Save waist neutral pose calibration to JSON."""
    clean_cal = dict(DEFAULT_WAIST_CALIBRATION)
    for key in DEFAULT_WAIST_CALIBRATION:
        val = float(calibration.get(key, DEFAULT_WAIST_CALIBRATION[key]))
        if not np.isfinite(val):
            print(f"[WAIST CALIBRATION] Failed to save: non-finite value for {key}")
            return False
        clean_cal[key] = val

    try:
        abs_file = os.path.abspath(calibration_file)
        os.makedirs(os.path.dirname(abs_file), exist_ok=True)
        with open(abs_file, "w", encoding="utf-8") as f:
            json.dump(clean_cal, f, indent=2)
        print(f"[WAIST CALIBRATION] Saved to {abs_file}")
        for key, val in clean_cal.items():
            print(f"  {key}: {val:+.3f} rad ({np.degrees(val):+.1f} deg)")
        return True
    except Exception as exc:
        print(f"[WAIST CALIBRATION] Failed to save: {exc}")
        return False


# ===================== LEG CALIBRATION I/O =====================
def compute_leg_calibration_offsets(landmarks, waist_yaw=0.0):
    """Compute neutral pose offsets from a natural standing pose.

    For legs, the neutral standing pose has:
    - Hip pitch ~ 0.0 (legs straight down)
    - Hip roll ~ 0.0 (legs vertical, no abduction)
    - Knee ~ 0.0 (straight legs)
    - Hip yaw, ankle pitch, ankle roll are kept at 0.0 (not tracked)

    Args:
        landmarks: MediaPipe world landmarks
        waist_yaw: Torso yaw angle (radians) to compensate for.
    """
    raw_right = compute_raw_leg_angles(landmarks, side="right", waist_yaw=waist_yaw)
    raw_left = compute_raw_leg_angles(landmarks, side="left", waist_yaw=waist_yaw)
    return {
        "right_hip_pitch_joint": float(raw_right["right_hip_pitch_joint"] - LEG_NEUTRAL_HIP_PITCH),
        "right_hip_roll_joint": float(raw_right["right_hip_roll_joint"] - LEG_NEUTRAL_HIP_ROLL),
        "left_hip_pitch_joint": float(raw_left["left_hip_pitch_joint"] - LEG_NEUTRAL_HIP_PITCH),
        "left_hip_roll_joint": float(raw_left["left_hip_roll_joint"] - LEG_NEUTRAL_HIP_ROLL),
    }


def load_leg_calibration(calibration_file=LEG_CALIBRATION_FILE):
    """Load leg neutral pose offsets from JSON, safely falling back to zero offsets on error."""
    defaults = dict(DEFAULT_LEG_CALIBRATION)
    if not os.path.exists(calibration_file):
        print(f"[LEG CALIBRATION] No calibration file at {calibration_file}; using zero offsets.")
        return defaults

    try:
        with open(calibration_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("Calibration JSON root must be an object/dict")

        for key in DEFAULT_LEG_CALIBRATION:
            if key in data:
                val = float(data[key])
                if not np.isfinite(val):
                    raise ValueError(f"Non-finite value for {key}: {val}")
                defaults[key] = val

        print(f"[LEG CALIBRATION] Loaded from {calibration_file}")
        for key, val in defaults.items():
            print(f"  {key}: {val:+.3f} rad ({np.degrees(val):+.1f} deg)")
        return defaults
    except Exception as exc:
        print(f"[LEG CALIBRATION] Invalid file at {calibration_file} ({exc}); using defaults.")
        return dict(DEFAULT_LEG_CALIBRATION)


def save_leg_calibration(calibration, calibration_file=LEG_CALIBRATION_FILE):
    """Save leg neutral pose calibration to JSON."""
    clean_cal = dict(DEFAULT_LEG_CALIBRATION)
    for key in DEFAULT_LEG_CALIBRATION:
        val = float(calibration.get(key, DEFAULT_LEG_CALIBRATION[key]))
        if not np.isfinite(val):
            print(f"[LEG CALIBRATION] Failed to save: non-finite value for {key}")
            return False
        clean_cal[key] = val

    try:
        abs_file = os.path.abspath(calibration_file)
        os.makedirs(os.path.dirname(abs_file), exist_ok=True)
        with open(abs_file, "w", encoding="utf-8") as f:
            json.dump(clean_cal, f, indent=2)
        print(f"[LEG CALIBRATION] Saved to {abs_file}")
        for key, val in clean_cal.items():
            print(f"  {key}: {val:+.3f} rad ({np.degrees(val):+.1f} deg)")
        return True
    except Exception as exc:
        print(f"[LEG CALIBRATION] Failed to save: {exc}")
        return False


# ===================== IK LEG CALIBRATION =====================

# IK-specific calibration file (stores leg proportions)
IK_LEG_CALIBRATION_FILE = os.path.join(PROJECT_ROOT, "config", "ik_leg_calibration.json")

DEFAULT_IK_LEG_CALIBRATION = {
    "right": {
        "hip_to_knee": HIP_TO_KNEE_LEN,
        "knee_to_ankle": KNEE_TO_ANKLE_LEN,
        "hip_offset_y": abs(R_HIP_PITCH_POS[1]),
        "hip_offset_z": R_HIP_PITCH_POS[2],
    },
    "left": {
        "hip_to_knee": HIP_TO_KNEE_LEN,
        "knee_to_ankle": KNEE_TO_ANKLE_LEN,
        "hip_offset_y": abs(L_HIP_PITCH_POS[1]),
        "hip_offset_z": L_HIP_PITCH_POS[2],
    },
}


def _validate_ik_leg_side_data(side_data, side):
    """Validate and sanitize one side's IK calibration dictionary."""
    base = dict(DEFAULT_IK_LEG_CALIBRATION[side])
    if not isinstance(side_data, dict):
        return base, False
    htk = side_data.get("hip_to_knee")
    kta = side_data.get("knee_to_ankle")
    try:
        htk_f = float(htk)
        kta_f = float(kta)
        hy_f = float(side_data.get("hip_offset_y", base["hip_offset_y"]))
        hz_f = float(side_data.get("hip_offset_z", base["hip_offset_z"]))
    except (TypeError, ValueError):
        return base, False
    if (not np.isfinite(htk_f) or not np.isfinite(kta_f) or not np.isfinite(hy_f) or not np.isfinite(hz_f)
            or htk_f < 0.05 or htk_f > 1.50 or kta_f < 0.05 or kta_f > 1.50):
        return base, False
    return {
        "hip_to_knee": htk_f,
        "knee_to_ankle": kta_f,
        "hip_offset_y": abs(hy_f),
        "hip_offset_z": hz_f,
    }, True


def load_ik_leg_calibration(calibration_file=IK_LEG_CALIBRATION_FILE, verbose=True):
    """Load IK leg proportions from JSON, safely falling back to defaults on error."""
    defaults = copy.deepcopy(DEFAULT_IK_LEG_CALIBRATION)
    if not os.path.exists(calibration_file):
        if verbose:
            print(f"[IK LEG CALIBRATION] No calibration file at {calibration_file}; using defaults.")
        return defaults

    try:
        with open(calibration_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("Calibration JSON root must be an object/dict")

        for side in ("right", "left"):
            if side in data:
                sanitized, ok = _validate_ik_leg_side_data(data[side], side)
                if not ok:
                    raise ValueError(f"Invalid leg proportion values for {side}")
                defaults[side] = sanitized

        print(f"[IK LEG CALIBRATION] Loaded from {calibration_file}")
        for side in ("right", "left"):
            for key, val in defaults[side].items():
                print(f"  {side}.{key}: {val:+.3f}")
        return defaults
    except Exception as exc:
        print(f"[IK LEG CALIBRATION] Invalid file at {calibration_file} ({exc}); using defaults.")
        return copy.deepcopy(DEFAULT_IK_LEG_CALIBRATION)


def save_ik_leg_calibration(calibration, calibration_file=IK_LEG_CALIBRATION_FILE):
    """Save IK leg proportions to JSON after validating lengths."""
    if not isinstance(calibration, dict):
        print("[IK LEG CALIBRATION] Failed to save: calibration must be a dict")
        return False

    clean_cal = copy.deepcopy(DEFAULT_IK_LEG_CALIBRATION)
    for side in ("right", "left"):
        if side not in calibration or not isinstance(calibration[side], dict):
            print(f"[IK LEG CALIBRATION] Failed to save: missing or invalid '{side}' entry")
            return False
        sanitized, ok = _validate_ik_leg_side_data(calibration[side], side)
        if not ok:
            print(f"[IK LEG CALIBRATION] Failed to save: invalid proportion values for '{side}'")
            return False
        clean_cal[side] = sanitized

    try:
        abs_file = os.path.abspath(calibration_file)
        os.makedirs(os.path.dirname(abs_file), exist_ok=True)
        with open(abs_file, "w", encoding="utf-8") as f:
            json.dump(clean_cal, f, indent=2)
        print(f"[IK LEG CALIBRATION] Saved to {abs_file}")
        for side in ("right", "left"):
            for key, val in clean_cal[side].items():
                print(f"  {side}.{key}: {val:+.3f}")
        return True
    except Exception as exc:
        print(f"[IK LEG CALIBRATION] Failed to save: {exc}")
        return False


def _extract_finite_leg_points(landmarks, indices):
    if landmarks is None or len(landmarks) <= max(indices):
        return None
    pts = []
    for idx in indices:
        lm = landmarks[idx]
        if lm is None or lm.x is None or lm.y is None or lm.z is None:
            return None
        pt = np.array([float(lm.x), float(lm.y), float(lm.z)], dtype=float)
        if not np.all(np.isfinite(pt)):
            return None
        pts.append(pt)
    return tuple(pts)


def compute_ik_leg_calibration_offsets(
    landmarks,
    waist_yaw=0.0,
    existing_calibration=None,
    valid_right=True,
    valid_left=True,
):
    """
    Compute IK leg proportions from a neutral standing pose calibration.

    Validates landmarks per leg independently. If only one leg is valid and
    `existing_calibration` is supplied, preserves the previous values for the other leg.
    Raises RuntimeError if IK solver is unavailable or ValueError if no leg can be calibrated.
    """
    if not _check_ik_available():
        raise RuntimeError(f"IK solver not available: {_IK_IMPORT_ERROR}")

    out = copy.deepcopy(existing_calibration) if isinstance(existing_calibration, dict) else copy.deepcopy(DEFAULT_IK_LEG_CALIBRATION)
    for side in ("right", "left"):
        sanitized, _ = _validate_ik_leg_side_data(out.get(side), side)
        out[side] = sanitized

    calibrated_any = False
    for side, indices, flag in (
        ("right", (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE), valid_right),
        ("left", (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE), valid_left),
    ):
        if not flag:
            continue
        pts = _extract_finite_leg_points(landmarks, indices)
        if pts is None:
            continue
        try:
            props = estimate_leg_proportions_from_landmarks(
                pts[0], pts[1], pts[2], waist_yaw=waist_yaw, side=side
            )
        except ValueError:
            continue
        out[side] = {
            "hip_to_knee": float(props.hip_to_knee),
            "knee_to_ankle": float(props.knee_to_ankle),
            "hip_offset_y": float(props.hip_offset_y),
            "hip_offset_z": float(props.hip_offset_z),
        }
        calibrated_any = True

    if not calibrated_any:
        raise ValueError("Cannot compute IK leg calibration: no leg had valid finite landmarks.")

    return out


def get_ik_leg_proportions(calibration_data=None, side="right"):
    """Get validated LegProportions object from calibration data or defaults."""
    if not _check_ik_available():
        raise RuntimeError(f"IK solver not available: {_IK_IMPORT_ERROR}")

    if calibration_data is None:
        calibration_data = load_ik_leg_calibration(verbose=False)

    raw_side = calibration_data.get(side) if isinstance(calibration_data, dict) else None
    side_data, _ = _validate_ik_leg_side_data(raw_side, side)
    return LegProportions(
        hip_to_knee=side_data["hip_to_knee"],
        knee_to_ankle=side_data["knee_to_ankle"],
        hip_offset_y=side_data["hip_offset_y"],
        hip_offset_z=side_data["hip_offset_z"],
    )


def map_legs_to_joints_ik(
    landmarks,
    joint_ranges,
    waist_yaw=0.0,
    ik_solvers=None,
    calibration_data=None,
    valid_right=True,
    valid_left=True,
    apply_smoothing=True,
):
    """
    Map 3D MediaPipe landmarks to G1 leg targets using IK for valid legs independently.

    Args:
        landmarks: MediaPipe world landmarks
        joint_ranges: Joint range dictionary from G1RobotController
        waist_yaw: Torso yaw compensation
        ik_solvers: Tuple of (right_solver, left_solver) or None to create new
        calibration_data: IK leg calibration data from load_ik_leg_calibration()
        valid_right: Whether right leg landmarks should be solved
        valid_left: Whether left leg landmarks should be solved
        apply_smoothing: Whether LegIKSolver applies internal EMA/rate-limiting

    Returns:
        (targets_dict_for_valid_joints, (right_solver, left_solver))
    """
    if not _check_ik_available():
        raise RuntimeError(f"IK solver not available: {_IK_IMPORT_ERROR}")

    if calibration_data is None:
        calibration_data = load_ik_leg_calibration(verbose=False)

    right_props = get_ik_leg_proportions(calibration_data, "right")
    left_props = get_ik_leg_proportions(calibration_data, "left")

    right_solver, left_solver = (None, None)
    if ik_solvers is not None:
        right_solver, left_solver = ik_solvers

    if right_solver is None:
        right_solver = LegIKSolver("right", right_props)
    else:
        right_solver.update_proportions(right_props, preserve_state=True)

    if left_solver is None:
        left_solver = LegIKSolver("left", left_props)
    else:
        left_solver.update_proportions(left_props, preserve_state=True)

    targets = {}

    if valid_right:
        pts_r = _extract_finite_leg_points(landmarks, (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE))
        if pts_r is not None:
            right_targets = right_solver.compute_targets(
                pts_r[0], pts_r[1], pts_r[2], waist_yaw, apply_smoothing=apply_smoothing
            )
            for name, val in right_targets.items():
                low, high = joint_ranges[name]
                targets[name] = float(np.clip(val, low, high))

    if valid_left:
        pts_l = _extract_finite_leg_points(landmarks, (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE))
        if pts_l is not None:
            left_targets = left_solver.compute_targets(
                pts_l[0], pts_l[1], pts_l[2], waist_yaw, apply_smoothing=apply_smoothing
            )
            for name, val in left_targets.items():
                low, high = joint_ranges[name]
                targets[name] = float(np.clip(val, low, high))

    return targets, (right_solver, left_solver)


# ===================== ONE EURO FILTER =====================
class OneEuroFilter:
    """Adaptive low-pass filter (Casiez et al., CHI 2012) for jitter-free, low-lag signals."""

    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._initialized = False
        self._x_prev = 0.0
        self._dx_prev = 0.0
        self._t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        cutoff = max(float(cutoff), 1e-6)
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return float(1.0 / (1.0 + tau / dt))

    def filter(self, value, timestamp=None, dt=None, min_cutoff=None, beta=None):
        """Filter a scalar sample using adaptive cutoff based on signal velocity."""
        if value is None or not np.isfinite(value):
            return self._x_prev if self._initialized else 0.0

        val = float(value)
        if not self._initialized:
            self._x_prev = val
            self._dx_prev = 0.0
            self._t_prev = float(timestamp) if timestamp is not None else None
            self._initialized = True
            return val

        if dt is not None and np.isfinite(dt) and dt > 0.0:
            step_dt = float(dt)
        elif timestamp is not None and self._t_prev is not None and float(timestamp) > self._t_prev:
            step_dt = float(timestamp) - self._t_prev
        else:
            step_dt = 1.0 / 30.0
        step_dt = float(np.clip(step_dt, 1e-4, 0.25))

        if timestamp is not None and np.isfinite(timestamp):
            self._t_prev = float(timestamp)

        raw_dx = (val - self._x_prev) / step_dt
        a_d = self._alpha(self.d_cutoff, step_dt)
        dx_hat = float(a_d * raw_dx + (1.0 - a_d) * self._dx_prev)

        mc = self.min_cutoff if min_cutoff is None else float(min_cutoff)
        b = self.beta if beta is None else float(beta)
        cutoff = max(1e-6, mc + b * abs(dx_hat))
        a = self._alpha(cutoff, step_dt)
        x_hat = float(a * val + (1.0 - a) * self._x_prev)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat

    def reset(self, value=None, timestamp=None):
        """Reset filter state, optionally seeding with an initial position."""
        if value is None or not np.isfinite(value):
            self._initialized = False
            self._x_prev = 0.0
            self._dx_prev = 0.0
            self._t_prev = None
        else:
            self._initialized = True
            self._x_prev = float(value)
            self._dx_prev = 0.0
            self._t_prev = float(timestamp) if timestamp is not None else None


class FilteredLandmark:
    """Lightweight landmark wrapper matching MediaPipe's .x/.y/.z/.visibility attributes."""

    __slots__ = ("x", "y", "z", "visibility", "presence")

    def __init__(self, x, y, z, visibility=None, presence=None):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
        self.visibility = visibility
        self.presence = presence


class LandmarkOneEuroFilter:
    """Independent per-landmark 3D One Euro Filter manager (3 filter instances per landmark)."""

    def __init__(
        self,
        indices,
        min_cutoff=LANDMARK_ONE_EURO_MIN_CUTOFF,
        beta=LANDMARK_ONE_EURO_BETA,
        d_cutoff=LANDMARK_ONE_EURO_D_CUTOFF,
    ):
        self.indices = tuple(int(i) for i in indices)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.filters = {
            idx: (
                OneEuroFilter(self.min_cutoff, self.beta, self.d_cutoff),
                OneEuroFilter(self.min_cutoff, self.beta, self.d_cutoff),
                OneEuroFilter(self.min_cutoff, self.beta, self.d_cutoff),
            )
            for idx in self.indices
        }

    def reset(self, indices=None):
        """Reset filters for specific landmark indices or all managed landmarks."""
        target_indices = self.indices if indices is None else indices
        for idx in target_indices:
            triple = self.filters.get(idx)
            if triple is not None:
                for filt in triple:
                    filt.reset()

    def filter_landmarks(self, landmarks, timestamp, indices=None):
        """Return a shallow-copied landmark list with managed indices One-Euro-filtered in place."""
        if landmarks is None:
            return None
        out = list(landmarks)
        target_indices = self.indices if indices is None else indices
        for idx in target_indices:
            if idx < 0 or idx >= len(out) or idx not in self.filters:
                continue
            lm = out[idx]
            if lm is None or lm.x is None or lm.y is None or lm.z is None:
                continue
            if not (np.isfinite(lm.x) and np.isfinite(lm.y) and np.isfinite(lm.z)):
                continue
            fx, fy, fz = self.filters[idx]
            out[idx] = FilteredLandmark(
                fx.filter(lm.x, timestamp=timestamp),
                fy.filter(lm.y, timestamp=timestamp),
                fz.filter(lm.z, timestamp=timestamp),
                visibility=getattr(lm, "visibility", None),
                presence=getattr(lm, "presence", None),
            )
        return out


class WaistTracker:
    """Independent waist yaw tracking with smoothing, deadband, limits, and hold-on-loss."""

    def __init__(self, neutral_offset=0.0, limit=WAIST_YAW_LIMIT, deadband=WAIST_DEADBAND,
                 ema_alpha=WAIST_EMA_ALPHA, max_speed=WAIST_MAX_SPEED):
        self.neutral_offset = float(neutral_offset)
        self.limit = float(limit)
        self.deadband = float(deadband)
        self.ema_alpha = float(ema_alpha)
        self.max_speed = float(max_speed)

        self.smoothed_target = 0.0  # Relative to neutral (0 = neutral pose)
        self.last_valid_time = 0.0
        self.tracking_active = False
        self.was_tracking_lost = True
        self.prev_twist = 0.0
        self.prev_time = 0.0

    def update(self, raw_twist, now, valid):
        """
        Update waist tracker with new raw twist measurement.

        Args:
            raw_twist: Raw torso twist from compute_waist_yaw_from_landmarks (radians), or None
            now: Current time (time.perf_counter())
            valid: Boolean, True if raw_twist is valid
        """
        if valid and raw_twist is not None and np.isfinite(raw_twist):
            # Apply neutral offset: twist relative to calibrated neutral
            relative_twist = raw_twist - self.neutral_offset
            relative_twist = normalize_angle(relative_twist)

            # Apply deadband
            if abs(relative_twist) < self.deadband:
                relative_twist = 0.0

            # Rate limiting (max angular speed)
            if self.tracking_active and self.prev_time > 0:
                dt = now - self.prev_time
                if dt > 0:
                    max_delta = self.max_speed * dt
                    delta = normalize_angle(relative_twist - self.prev_twist)
                    if abs(delta) > max_delta:
                        relative_twist = normalize_angle(self.prev_twist + np.sign(delta) * max_delta)

            # EMA smoothing
            if self.was_tracking_lost:
                # First valid frame after loss - initialize without smoothing
                self.smoothed_target = relative_twist
                self.was_tracking_lost = False
                print(f"\n[WAIST] Tracking resumed.")
            else:
                self.smoothed_target = (
                    self.ema_alpha * relative_twist
                    + (1.0 - self.ema_alpha) * self.smoothed_target
                )

            # Clamp to limits
            self.smoothed_target = float(np.clip(self.smoothed_target, -self.limit, self.limit))

            self.last_valid_time = now
            self.prev_twist = relative_twist
            self.prev_time = now
            self.tracking_active = True

        else:
            self.check_timeout(now, timeout_sec=0.5)

    def check_timeout(self, now, timeout_sec=0.5):
        """Transition to tracking-lost state and hold last target if valid samples timed out."""
        if self.tracking_active and (now - self.last_valid_time > timeout_sec):
            self.tracking_active = False
            self.was_tracking_lost = True
            print(f"\n[WAIST] TRACKING LOST - holding last target ({np.degrees(self.smoothed_target):+.1f} deg).")
            return True
        return False

    def get_target(self):
        """Get current calibrated waist target (radians relative to calibrated neutral, clamped to ±limit)."""
        return float(np.clip(self.smoothed_target, -self.limit, self.limit))

    def get_relative_target(self):
        """Get current waist target relative to neutral (for HUD display)."""
        return self.get_target()

    def reset(self):
        self.smoothed_target = 0.0
        self.prev_twist = 0.0
        self.prev_time = 0.0
        self.last_valid_time = 0.0
        self.tracking_active = False
        self.was_tracking_lost = True


# ===================== LEG TRACKER =====================
class LegTracker:
    """Independent per-leg tracking state with hold-on-loss, smooth resume, EMA smoothing, deadband, and rate limiting.

    Tracks 3 active joints per leg: hip_pitch, hip_roll, knee.
    Hip yaw, ankle pitch, ankle roll are held at neutral (0.0).
    """

    def __init__(self, label, leg_joints, neutral_offsets=None,
                 hip_pitch_limit=LEG_HIP_PITCH_LIMIT, hip_roll_limit=LEG_HIP_ROLL_LIMIT,
                 knee_limit=LEG_KNEE_LIMIT, deadband=LEG_DEADBAND,
                 ema_alpha=LEG_EMA_ALPHA, max_speed=LEG_MAX_SPEED):
        self.label = label  # "Right" or "Left"
        self.leg_joints = list(leg_joints)
        self.neutral_offsets = dict(neutral_offsets) if neutral_offsets else {}

        # Active joints (tracked)
        self.active_joints = [
            f"{label.lower()}_hip_pitch_joint",
            f"{label.lower()}_hip_roll_joint",
            f"{label.lower()}_knee_joint",
        ]
        # Passive joints (held at neutral)
        self.passive_joints = [
            f"{label.lower()}_hip_yaw_joint",
            f"{label.lower()}_ankle_pitch_joint",
            f"{label.lower()}_ankle_roll_joint",
        ]

        # Limits per joint
        self.limits = {
            self.active_joints[0]: float(hip_pitch_limit),
            self.active_joints[1]: float(hip_roll_limit),
            self.active_joints[2]: float(knee_limit),
        }

        # Deadband per active joint
        self.deadband = {
            self.active_joints[0]: float(deadband),
            self.active_joints[1]: float(deadband),
            self.active_joints[2]: float(deadband),
        }

        # EMA smoothing
        self.ema_alpha = float(ema_alpha)
        # Rate limiting (max angular speed rad/s)
        self.max_speed = float(max_speed)

        # State
        self.smoothed = {}
        # Initialize all joints to neutral/standing pose
        self.smoothed[self.active_joints[0]] = LEG_NEUTRAL_HIP_PITCH
        self.smoothed[self.active_joints[1]] = LEG_NEUTRAL_HIP_ROLL
        self.smoothed[self.active_joints[2]] = LEG_NEUTRAL_KNEE
        for j in self.passive_joints:
            self.smoothed[j] = 0.0

        self.prev_raw = {j: 0.0 for j in self.active_joints}
        self.last_raw = {j: 0.0 for j in self.active_joints}
        self.last_valid_time = 0.0
        self.prev_time = 0.0
        self.tracking_active = False
        self.was_tracking_lost = True
        self.resume_counter = 0
        self.valid_streak = 0
        self._last_call_time = 0.0

    def update(self, valid, mapped_targets, raw_angles, now):
        """Update leg tracker with new measurements.

        Args:
            valid: Boolean, True if leg landmarks are valid
            mapped_targets: Dict of calibrated, limit-clamped targets for this leg
            raw_angles: Dict of raw (uncalibrated) angles for this leg
            now: Current time (time.perf_counter())
        """
        call_dt = (now - self._last_call_time) if (self._last_call_time > 0.0 and now > self._last_call_time) else (1.0 / 30.0)
        call_dt = float(min(call_dt, 0.25))
        self._last_call_time = now

        # Debounce: an inactive/lost leg must be valid for LEG_VALID_FRAMES frames in a row
        # before activation (blocking desk glitches); once active, single-frame blips hold without
        # forcing another full streak lock until check_timeout() expires tracking (>0.5s).
        has_sample = bool(valid and mapped_targets is not None and raw_angles is not None)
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

            for j in self.active_joints:
                self.prev_raw[j] = raw_angles.get(j, self.prev_raw[j])
                self.last_raw[j] = raw_angles.get(j, self.prev_raw[j])

            if self.was_tracking_lost:
                self.was_tracking_lost = False
                self.resume_counter = 0
                print(f"\n[TRACKING] {self.label} leg resumed smoothly.")
            self.tracking_active = True

            # Ramp up smoothing alpha for smooth resume
            if self.resume_counter < RESUME_RAMP_FRAMES:
                self.resume_counter += 1
                eff_alpha = BASE_SMOOTHING_ALPHA * (self.resume_counter / RESUME_RAMP_FRAMES)
            else:
                eff_alpha = self.ema_alpha

            max_delta = self.max_speed * dt
            for name in self.active_joints:
                target = mapped_targets.get(name, self.smoothed[name])

                # Apply deadband
                if abs(target) < self.deadband[name]:
                    target = 0.0

                # EMA smoothing first, then enforce angular speed limit on output delta
                candidate = eff_alpha * target + (1.0 - eff_alpha) * self.smoothed[name]
                delta = candidate - self.smoothed[name]
                if abs(delta) > max_delta:
                    candidate = self.smoothed[name] + np.sign(delta) * max_delta

                # Clamp to limits
                if name in self.limits:
                    low = 0.0 if "knee" in name else -self.limits[name]
                    candidate = float(np.clip(candidate, low, self.limits[name]))
                self.smoothed[name] = float(candidate)

            # Passive joints stay at neutral
            for name in self.passive_joints:
                self.smoothed[name] = 0.0

        else:
            # Hold last valid target immediately; transition to TRACKING LOST after grace period
            self.check_timeout(now, timeout_sec=0.5)
            self._return_to_standing_if_lost(now, call_dt)

    def _return_to_standing_if_lost(self, now, dt):
        """After a long loss, ease the active joints back to the standing pose instead of holding a raised leg."""
        if self.tracking_active or self.last_valid_time <= 0.0:
            return
        if now - self.last_valid_time <= LEG_RETURN_DELAY_SEC:
            return
        step = LEG_RETURN_SPEED * dt
        for name in self.active_joints:
            cur = self.smoothed[name]
            self.smoothed[name] = float(cur - np.sign(cur) * min(abs(cur), step))

    def check_timeout(self, now, timeout_sec=0.5):
        """Check if tracking has timed out and transition to hold state."""
        if self.tracking_active and (now - self.last_valid_time > timeout_sec):
            self.tracking_active = False
            self.was_tracking_lost = True
            print(f"\n[TRACKING] {self.label} leg TRACKING LOST (timeout) - holding, then easing to standing.")
            return True
        return False

    def get_targets(self):
        """Get current smoothed targets for all 6 leg joints (3 active + 3 passive)."""
        return dict(self.smoothed)

    def get_active_targets(self):
        """Get current smoothed targets for the 3 active joints only."""
        return {j: self.smoothed[j] for j in self.active_joints}

    def is_active(self):
        return self.tracking_active

    def reset(self):
        """Reset to neutral standing pose."""
        self.smoothed[self.active_joints[0]] = LEG_NEUTRAL_HIP_PITCH
        self.smoothed[self.active_joints[1]] = LEG_NEUTRAL_HIP_ROLL
        self.smoothed[self.active_joints[2]] = LEG_NEUTRAL_KNEE
        for j in self.passive_joints:
            self.smoothed[j] = 0.0
        self.prev_raw = {j: 0.0 for j in self.active_joints}
        self.last_raw = {j: 0.0 for j in self.active_joints}
        self.last_valid_time = 0.0
        self.prev_time = 0.0
        self.tracking_active = False
        self.was_tracking_lost = True
        self.resume_counter = 0
        self.valid_streak = 0
        self._last_call_time = 0.0


# ===================== BILATERAL LEG TRACKER =====================
class BilateralLegTracker:
    """Coordinates independent right- and left-leg pose tracking."""

    def __init__(self, joint_ranges):
        self.joint_ranges = joint_ranges
        self.right = LegTracker("Right", RIGHT_LEG_JOINTS)
        self.left = LegTracker("Left", LEFT_LEG_JOINTS)

    def process_frame(self, world_landmarks, valid_right, valid_left, now,
                      neutral_offsets=None, waist_yaw=0.0):
        has_right = bool(valid_right and world_landmarks is not None)
        has_left = bool(valid_left and world_landmarks is not None)

        mapped = None
        raw_right = None
        raw_left = None

        if has_right or has_left:
            mapped = map_legs_to_joints(
                world_landmarks,
                self.joint_ranges,
                neutral_offsets=neutral_offsets,
                waist_yaw=waist_yaw,
            )
            if has_right:
                raw_right = compute_raw_leg_angles(world_landmarks, side="right", waist_yaw=waist_yaw)
            if has_left:
                raw_left = compute_raw_leg_angles(world_landmarks, side="left", waist_yaw=waist_yaw)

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

        self.right.update(has_right, right_targets, raw_right, now)
        self.left.update(has_left, left_targets, raw_left, now)

    def check_timeouts(self, now, timeout_sec=0.5):
        r_timed_out = self.right.check_timeout(now, timeout_sec=timeout_sec)
        l_timed_out = self.left.check_timeout(now, timeout_sec=timeout_sec)
        return r_timed_out, l_timed_out

    def reset_for_calibration(self):
        self.right.reset()
        self.left.reset()


# ===================== MUJOCO ROBOT CONTROLLER =====================
class G1RobotController:
    """Loads the fixed-base G1 MJCF model and provides PD control + standing stabilization."""

    def __init__(self, model_path=MODEL_PATH, dof_damping=10.0):
        self.model_path = os.path.abspath(model_path)
        self.model = mujoco.MjModel.from_xml_path(self.model_path)
        self.data = mujoco.MjData(self.model)

        self.joint_ids = {}
        self.actuator_ids = {}
        self.joint_ranges = {}
        self.qpos_indices = {}
        self.qvel_indices = {}
        self.actuator_force_limits = {}

        all_joints = list(SAFE_STANDING_POSE.keys()) + list(ALL_CONTROL_JOINTS)
        # Also include arm joints for joint registration (they're not in SAFE_STANDING_POSE anymore)
        all_joints += list(RIGHT_ARM_JOINTS) + list(LEFT_ARM_JOINTS)
        for name in all_joints:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if jid < 0:
                raise ValueError(f"Joint not found in MJCF model: {name}")
            if aid < 0:
                raise ValueError(f"Actuator not found in MJCF model: {name}")

            self.joint_ids[name] = jid
            self.actuator_ids[name] = aid
            self.joint_ranges[name] = self.model.jnt_range[jid].copy()
            self.qpos_indices[name] = int(self.model.jnt_qposadr[jid])
            self.qvel_indices[name] = int(self.model.jnt_dofadr[jid])

            # In g1_23dof.xml, torque limits are defined via actuatorfrcrange on each <joint>.
            if self.model.jnt_actfrclimited[jid]:
                self.actuator_force_limits[name] = self.model.jnt_actfrcrange[jid].copy()
            elif self.model.actuator_forcelimited[aid]:
                self.actuator_force_limits[name] = self.model.actuator_forcerange[aid].copy()
            else:
                self.actuator_force_limits[name] = np.array([-np.inf, np.inf], dtype=float)

            # Keep MJCF jnt_stiffness (0.0) untouched so no artificial spring fights the motors.
            # Use lower damping for gripper prismatic joints and low-inertia Dex1 wrist to avoid instability/overdamping.
            if name in RIGHT_GRIPPER_JOINTS or name in LEFT_GRIPPER_JOINTS:
                self.model.dof_damping[self.qvel_indices[name]] = 1.0
            elif name == "right_wrist_roll_joint" or name == "left_wrist_roll_joint":
                self.model.dof_damping[self.qvel_indices[name]] = 2.0
            else:
                self.model.dof_damping[self.qvel_indices[name]] = float(dof_damping)

        # Clamped standing targets so non-tracked joints are always commanded inside valid ranges.
        self.standing_targets = {
            name: self.clamp_to_range(val, name) for name, val in SAFE_STANDING_POSE.items()
        }

    def clamp_to_range(self, value, joint_name):
        low, high = self.joint_ranges[joint_name]
        return float(np.clip(value, low, high))

    def clamp_torque(self, torque, joint_name):
        low, high = self.actuator_force_limits[joint_name]
        return float(np.clip(torque, low, high))

    def reset_to_standing_pose(self, right_arm_pose=None, left_arm_pose=None):
        """Initialize the fixed-base robot in a safe standing pose."""
        mujoco.mj_resetData(self.model, self.data)
        for name, target in self.standing_targets.items():
            self.data.qpos[self.qpos_indices[name]] = target

        # Default arm poses (hanging naturally)
        default_right_arm = {
            "right_shoulder_pitch_joint": 0.0,
            "right_shoulder_roll_joint": -0.15,
            "right_shoulder_yaw_joint": 0.0,
            "right_elbow_joint": 1.25,
            "right_wrist_roll_joint": 0.0,
        }
        default_left_arm = DEFAULT_LEFT_ARM_STANDING

        right_init = right_arm_pose if right_arm_pose is not None else default_right_arm
        for name in RIGHT_ARM_JOINTS:
            val = right_init.get(name, 0.0)
            self.data.qpos[self.qpos_indices[name]] = self.clamp_to_range(val, name)

        left_init = left_arm_pose if left_arm_pose is not None else default_left_arm
        for name in LEFT_ARM_JOINTS:
            val = left_init.get(name, 0.0)
            self.data.qpos[self.qpos_indices[name]] = self.clamp_to_range(val, name)

        # Initialize grippers to open position
        for name in RIGHT_GRIPPER_JOINTS:
            self.data.qpos[self.qpos_indices[name]] = GRIPPER_OPEN_POS
        for name in LEFT_GRIPPER_JOINTS:
            self.data.qpos[self.qpos_indices[name]] = GRIPPER_OPEN_POS

        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _apply_pd(self, name, target_pos, kp, kd):
        aid = self.actuator_ids[name]
        qpos_idx = self.qpos_indices[name]
        qvel_idx = self.qvel_indices[name]

        clamped_target = self.clamp_to_range(target_pos, name)
        current_pos = float(self.data.qpos[qpos_idx])
        current_vel = float(self.data.qvel[qvel_idx])

        torque = kp * (clamped_target - current_pos) - kd * current_vel
        self.data.ctrl[aid] = self.clamp_torque(torque, name)

    def apply_controls(self, right_arm_targets, left_arm_targets=None, waist_target=None,
                         right_leg_targets=None, left_leg_targets=None):
        """Apply independent PD control to arms, grippers, optional waist yaw, legs, and standing stabilization."""
        if left_arm_targets is None:
            left_arm_targets = DEFAULT_LEFT_ARM_STANDING

        active_waist = waist_target is not None and np.isfinite(waist_target)
        active_right_leg = right_leg_targets is not None
        active_left_leg = left_leg_targets is not None

        for name, target in self.standing_targets.items():
            # Skip gripper joints (controlled via arm targets) and actively tracked waist
            if name in RIGHT_GRIPPER_JOINTS or name in LEFT_GRIPPER_JOINTS:
                continue
            if active_waist and name == WAIST_YAW_JOINT:
                continue
            # Skip actively tracked leg joints
            if active_right_leg and name in RIGHT_LEG_JOINTS:
                continue
            if active_left_leg and name in LEFT_LEG_JOINTS:
                continue
            self._apply_pd(name, target, STABILIZED_KP[name], STABILIZED_KD[name])

        if active_waist:
            self._apply_pd(
                WAIST_YAW_JOINT,
                float(waist_target),
                STABILIZED_KP[WAIST_YAW_JOINT],
                STABILIZED_KD[WAIST_YAW_JOINT],
            )

        if active_right_leg:
            for name in RIGHT_LEG_JOINTS:
                target = right_leg_targets.get(name, 0.0)
                # Use higher gains for tracked leg joints
                self._apply_pd(name, target, STABILIZED_KP[name], STABILIZED_KD[name])

        if active_left_leg:
            for name in LEFT_LEG_JOINTS:
                target = left_leg_targets.get(name, 0.0)
                # Use higher gains for tracked leg joints
                self._apply_pd(name, target, STABILIZED_KP[name], STABILIZED_KD[name])

        for name in RIGHT_ARM_JOINTS:
            target = right_arm_targets.get(name, 0.0)
            self._apply_pd(name, target, RIGHT_ARM_KP[name], RIGHT_ARM_KD[name])

        for name in RIGHT_GRIPPER_JOINTS:
            target = right_arm_targets.get(name, GRIPPER_OPEN_POS)
            self._apply_pd(name, target, RIGHT_GRIPPER_KP[name], RIGHT_GRIPPER_KD[name])

        for name in LEFT_ARM_JOINTS:
            target = left_arm_targets.get(name, 0.0)
            self._apply_pd(name, target, LEFT_ARM_KP[name], LEFT_ARM_KD[name])

        for name in LEFT_GRIPPER_JOINTS:
            target = left_arm_targets.get(name, GRIPPER_OPEN_POS)
            self._apply_pd(name, target, LEFT_GRIPPER_KP[name], LEFT_GRIPPER_KD[name])

    def step(self, right_arm_targets, left_arm_targets=None, waist_target=None,
             right_leg_targets=None, left_leg_targets=None):
        """Apply controls and advance MuJoCo physics by one step."""
        self.apply_controls(right_arm_targets, left_arm_targets, waist_target=waist_target,
                          right_leg_targets=right_leg_targets, left_leg_targets=left_leg_targets)
        mujoco.mj_step(self.model, self.data)


# ===================== 3D POSE TO JOINT MAPPING =====================
def get_landmark_3d(landmarks, idx):
    """Extract 3D landmark position [x, y, z]."""
    lm = landmarks[idx]
    return np.array([float(lm.x), float(lm.y), float(lm.z)], dtype=float)


def are_arm_vectors_valid(
    landmarks,
    min_norm=MIN_VECTOR_NORM,
    indices=(RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
):
    """Return True if shoulder, elbow, wrist exist, are finite, and have non-zero segments."""
    if landmarks is None or len(landmarks) <= max(indices):
        return False
    pts = []
    for idx in indices:
        lm = landmarks[idx]
        if lm.x is None or lm.y is None or lm.z is None:
            return False
        pt = np.array([lm.x, lm.y, lm.z], dtype=float)
        if not np.all(np.isfinite(pt)):
            return False
        pts.append(pt)
    se = pts[1] - pts[0]
    ew = pts[2] - pts[1]
    return float(np.linalg.norm(se)) >= min_norm and float(np.linalg.norm(ew)) >= min_norm


def are_left_arm_vectors_valid(landmarks, min_norm=MIN_VECTOR_NORM):
    """Return True if left shoulder, elbow, wrist exist, are finite, and have non-zero segments."""
    return are_arm_vectors_valid(
        landmarks,
        min_norm=min_norm,
        indices=(LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
    )


def check_landmark_visibility(
    image_landmarks,
    world_landmarks=None,
    min_visibility=0.5,
    indices=(RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
):
    """Validate visibility and geometry of arm landmarks for the given landmark indices.

    Defaults to the right arm for Part 1 compatibility.
    Image landmarks provide reliable visibility scores; world landmarks provide
    3D metric coordinates when available.
    """
    if image_landmarks is None or len(image_landmarks) <= max(indices):
        return False

    for idx in indices:
        lm = image_landmarks[idx]
        vis = getattr(lm, "visibility", None)
        if vis is None or not np.isfinite(vis) or vis <= min_visibility:
            return False
        if lm.x is None or lm.y is None or not (np.isfinite(lm.x) and np.isfinite(lm.y)):
            return False

    if world_landmarks is not None:
        if not are_arm_vectors_valid(world_landmarks, indices=indices):
            return False
        for idx in indices:
            wlm = world_landmarks[idx]
            wvis = getattr(wlm, "visibility", None)
            if wvis is not None and (not np.isfinite(wvis) or wvis <= min_visibility):
                return False
    else:
        if not are_arm_vectors_valid(image_landmarks, indices=indices):
            return False

    return True


def check_right_landmark_visibility(image_landmarks, world_landmarks=None, min_visibility=0.5):
    """Validate visibility and 3D geometry of right-arm landmarks."""
    return check_landmark_visibility(
        image_landmarks,
        world_landmarks=world_landmarks,
        min_visibility=min_visibility,
        indices=(RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
    )


def check_left_landmark_visibility(image_landmarks, world_landmarks=None, min_visibility=0.5):
    """Validate visibility and 3D geometry of left-arm landmarks."""
    return check_landmark_visibility(
        image_landmarks,
        world_landmarks=world_landmarks,
        min_visibility=min_visibility,
        indices=(LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
    )


def check_bilateral_landmark_visibility(image_landmarks, world_landmarks=None, min_visibility=0.5):
    """Return (valid_right, valid_left) independently for right and left arms."""
    return (
        check_right_landmark_visibility(image_landmarks, world_landmarks=world_landmarks, min_visibility=min_visibility),
        check_left_landmark_visibility(image_landmarks, world_landmarks=world_landmarks, min_visibility=min_visibility),
    )


# ===================== LEG LANDMARK VALIDITY =====================
def are_leg_vectors_valid(
    landmarks,
    min_norm=MIN_VECTOR_NORM,
    indices=(RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
):
    """Return True if hip, knee, ankle exist, are finite, and have non-zero segments."""
    if landmarks is None or len(landmarks) <= max(indices):
        return False
    pts = []
    for idx in indices:
        lm = landmarks[idx]
        if lm.x is None or lm.y is None or lm.z is None:
            return False
        pt = np.array([lm.x, lm.y, lm.z], dtype=float)
        if not np.all(np.isfinite(pt)):
            return False
        pts.append(pt)
    hk = pts[1] - pts[0]
    ka = pts[2] - pts[1]
    return float(np.linalg.norm(hk)) >= min_norm and float(np.linalg.norm(ka)) >= min_norm


def are_left_leg_vectors_valid(landmarks, min_norm=MIN_VECTOR_NORM):
    """Return True if left hip, knee, ankle exist, are finite, and have non-zero segments."""
    return are_leg_vectors_valid(
        landmarks,
        min_norm=min_norm,
        indices=(LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
    )


def _leg_part_thresholds(min_visibility=None, ankle_min_visibility=None):
    """Resolve (hip, knee, ankle) visibility thresholds consistently."""
    if min_visibility is None:
        hk = LEG_MIN_VISIBILITY
        ak = LEG_ANKLE_MIN_VISIBILITY if ankle_min_visibility is None else float(ankle_min_visibility)
    else:
        hk = float(min_visibility)
        ak = float(min_visibility) if ankle_min_visibility is None else float(ankle_min_visibility)
    return (hk, hk, ak)


def _check_single_leg_in_frame(image_landmarks, indices, margin=LEG_FRAME_MARGIN):
    """Return per-part (hip_in, knee_in, ankle_in) booleans for one leg."""
    if image_landmarks is None or len(image_landmarks) <= max(indices):
        return (False, False, False)
    parts_in = []
    for idx in indices:
        lm = image_landmarks[idx]
        if lm.x is None or lm.y is None or not (np.isfinite(lm.x) and np.isfinite(lm.y)):
            parts_in.append(False)
        elif lm.x < margin or lm.x > 1.0 - margin or lm.y < margin or lm.y > 1.0 - margin:
            parts_in.append(False)
        else:
            parts_in.append(True)
    return tuple(parts_in)


def diagnose_leg_tracking(
    image_landmarks,
    world_landmarks=None,
    indices=(RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
    min_visibility=None,
    ankle_min_visibility=None,
    frame_margin=LEG_FRAME_MARGIN,
):
    """Inspect leg landmarks and return visibility, in-frame flags, validity, and rejection reason."""
    part_names = ("hip", "kn", "ank")
    thresholds = _leg_part_thresholds(min_visibility, ankle_min_visibility)

    if image_landmarks is None or len(image_landmarks) <= max(indices):
        return {
            "valid_vis": False,
            "in_frame": False,
            "valid": False,
            "visibilities": (0.0, 0.0, 0.0),
            "in_frame_parts": (False, False, False),
            "reason": "NO_POSE",
        }

    vis_list = []
    coords_finite = True
    low_vis_fails = []
    for part_name, idx, thresh in zip(part_names, indices, thresholds):
        lm = image_landmarks[idx]
        vis = getattr(lm, "visibility", None)
        vis_val = float(vis) if (vis is not None and np.isfinite(vis)) else 0.0
        vis_list.append(vis_val)
        if lm.x is None or lm.y is None or not (np.isfinite(lm.x) and np.isfinite(lm.y)):
            coords_finite = False
        if vis is None or not np.isfinite(vis) or vis <= thresh:
            low_vis_fails.append(f"{part_name}={vis_val:.2f}<={thresh:.2f}")

    in_frame_parts = _check_single_leg_in_frame(image_landmarks, indices, margin=frame_margin)
    in_frame = all(in_frame_parts)

    world_vis_fail = None
    if world_landmarks is not None:
        vec_ok = are_leg_vectors_valid(world_landmarks, indices=indices)
        if len(world_landmarks) > max(indices):
            for part_name, idx, thresh in zip(part_names, indices, thresholds):
                wlm = world_landmarks[idx]
                wvis = getattr(wlm, "visibility", None)
                if wvis is not None and (not np.isfinite(wvis) or wvis <= thresh):
                    if world_vis_fail is None:
                        wv_val = float(wvis) if np.isfinite(wvis) else 0.0
                        world_vis_fail = f"{part_name}={wv_val:.2f}<={thresh:.2f}"
        else:
            vec_ok = False
    else:
        vec_ok = are_leg_vectors_valid(image_landmarks, indices=indices)

    vis_ok = coords_finite and (len(low_vis_fails) == 0) and (world_vis_fail is None) and vec_ok
    if not coords_finite:
        reason = "NAN_LM"
    elif not in_frame:
        out_parts = [p for p, ok in zip(part_names, in_frame_parts) if not ok]
        reason = f"OUT_OF_FRAME({','.join(out_parts)})"
    elif low_vis_fails:
        reason = f"LOW_VIS({low_vis_fails[0]})"
    elif world_vis_fail is not None:
        reason = f"LOW_WVIS({world_vis_fail})"
    elif not vec_ok:
        reason = "BAD_3D_VEC"
    else:
        reason = "OK"

    return {
        "valid_vis": bool(vis_ok),
        "in_frame": bool(in_frame),
        "valid": bool(vis_ok and in_frame),
        "visibilities": tuple(vis_list),
        "in_frame_parts": in_frame_parts,
        "reason": reason,
    }


def diagnose_bilateral_leg_tracking(
    image_landmarks,
    world_landmarks=None,
    min_visibility=None,
    ankle_min_visibility=None,
    frame_margin=LEG_FRAME_MARGIN,
):
    """Return independent (right_diag, left_diag) dictionaries from diagnose_leg_tracking."""
    r_diag = diagnose_leg_tracking(
        image_landmarks,
        world_landmarks=world_landmarks,
        indices=(RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
        min_visibility=min_visibility,
        ankle_min_visibility=ankle_min_visibility,
        frame_margin=frame_margin,
    )
    l_diag = diagnose_leg_tracking(
        image_landmarks,
        world_landmarks=world_landmarks,
        indices=(LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
        min_visibility=min_visibility,
        ankle_min_visibility=ankle_min_visibility,
        frame_margin=frame_margin,
    )
    return r_diag, l_diag


def check_leg_landmark_visibility(
    image_landmarks,
    world_landmarks=None,
    min_visibility=None,
    indices=(RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
):
    """Validate visibility and geometry of leg landmarks for the given landmark indices."""
    diag = diagnose_leg_tracking(
        image_landmarks,
        world_landmarks=world_landmarks,
        indices=indices,
        min_visibility=min_visibility,
    )
    return diag["valid_vis"]


def check_right_leg_landmark_visibility(image_landmarks, world_landmarks=None, min_visibility=None):
    """Validate visibility and 3D geometry of right-leg landmarks."""
    return check_leg_landmark_visibility(
        image_landmarks,
        world_landmarks=world_landmarks,
        min_visibility=min_visibility,
        indices=(RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
    )


def check_left_leg_landmark_visibility(image_landmarks, world_landmarks=None, min_visibility=None):
    """Validate visibility and 3D geometry of left-leg landmarks."""
    return check_leg_landmark_visibility(
        image_landmarks,
        world_landmarks=world_landmarks,
        min_visibility=min_visibility,
        indices=(LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
    )


def legs_inside_frame(image_landmarks, margin=LEG_FRAME_MARGIN):
    """Return (right_leg_in_frame, left_leg_in_frame) using normalized IMAGE landmarks.

    A leg whose hip, knee or ankle is outside the image (or within `margin` of the edge) is being
    guessed by the model, however high its reported visibility is. Seated desk users hit this.
    """
    r_in = all(_check_single_leg_in_frame(image_landmarks, (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE), margin=margin))
    l_in = all(_check_single_leg_in_frame(image_landmarks, (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE), margin=margin))
    return (r_in, l_in)


def check_bilateral_leg_landmark_visibility(image_landmarks, world_landmarks=None, min_visibility=None):
    """Return (valid_right_leg, valid_left_leg) independently for right and left legs."""
    return (
        check_right_leg_landmark_visibility(image_landmarks, world_landmarks=world_landmarks, min_visibility=min_visibility),
        check_left_leg_landmark_visibility(image_landmarks, world_landmarks=world_landmarks, min_visibility=min_visibility),
    )


def mp_to_robot_vector(v_mp):
    """Transform a 3D vector from mirrored MediaPipe coordinates to G1 world coordinates.

    Mirrored MediaPipe frame (user facing webcam):
      +x_mp: right in mirrored image (user's right side)
      +y_mp: down
      +z_mp: away from camera (so -z_mp is toward camera = forward from user)

    G1 MuJoCo robot frame:
      +X_robot: forward
      +Y_robot: left (so -Y_robot is robot's right side)
      +Z_robot: up
    """
    return np.array([-v_mp[2], -v_mp[0], -v_mp[1]], dtype=float)


def calculate_angle(a, b, c):
    """Calculate interior angle (radians, [0, pi]) at vertex b between segments ba and bc."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    ba = a - b
    bc = c - b
    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))
    if norm_ba < MIN_VECTOR_NORM or norm_bc < MIN_VECTOR_NORM:
        return np.pi
    cosine_angle = float(np.dot(ba, bc) / (norm_ba * norm_bc))
    return float(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))


def compensate_torso_yaw(pt, waist_yaw):
    """Rotate a mirrored MediaPipe 3D point into the torso-relative frame by undoing waist_yaw.

    In mirrored MediaPipe coords (+x right, +y down, -z forward), waist_yaw > 0 means torso rotated
    left (+Z_robot), so undoing waist_yaw rotates by -waist_yaw around +Z_robot (+waist_yaw around +Y_mp).
    """
    if waist_yaw is None or not np.isfinite(waist_yaw) or abs(waist_yaw) <= 1e-6:
        return pt
    cw, sw = float(np.cos(waist_yaw)), float(np.sin(waist_yaw))
    x, z = float(pt[0]), float(pt[2])
    return np.array([x * cw - z * sw, float(pt[1]), x * sw + z * cw], dtype=float)


def _rot_x(angle):
    c, s = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def _rot_y(angle):
    c, s = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def _rot_z(angle):
    c, s = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


# Exact G1 MJCF arm chain constants from assets/g1_23dof.xml
_G1_SHOULDER_CANT_RAD = 2.0 * float(np.arctan2(0.139201, 0.990264))  # ~16.0 deg cant


def _compute_raw_arm_angles_for_side(
    landmarks,
    side="right",
    prev_pitch=None,
    prev_roll=None,
    waist_yaw=0.0,
):
    """Exact closed-form 4-DOF analytical IK for G1 right or left arm from 3D MediaPipe landmarks.

    Matches assets/g1_23dof.xml kinematic chain including:
      - +/-16.0 deg shoulder_pitch_link / shoulder_roll_link cant around X
      - Upper arm offset: shoulder_roll -> shoulder_yaw [0, +/-0.00624, -0.1032] + elbow [0.015783, 0, -0.080518]
      - Forearm offset: elbow -> dex1_base [0.1, +/-0.00188791, -0.01]
      - 1-step shoulder_yaw refinement to cancel elbow offset swing
    Solves (shoulder_pitch, shoulder_roll, shoulder_yaw, elbow) with wrist_roll held at 0.0.
    """
    is_right = side == "right"
    if is_right:
        default_pose = DEFAULT_RIGHT_ARM_HANGING
        valid = are_arm_vectors_valid(landmarks)
        s_idx, e_idx, w_idx = RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST
        s_sign = -1.0
        roll_low, roll_high = -2.2515, 1.5882
    else:
        default_pose = DEFAULT_LEFT_ARM_HANGING
        valid = are_left_arm_vectors_valid(landmarks)
        s_idx, e_idx, w_idx = LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST
        s_sign = 1.0
        roll_low, roll_high = -1.5882, 2.2515

    if not valid:
        return dict(default_pose)

    shoulder = compensate_torso_yaw(get_landmark_3d(landmarks, s_idx), waist_yaw)
    elbow = compensate_torso_yaw(get_landmark_3d(landmarks, e_idx), waist_yaw)
    wrist = compensate_torso_yaw(get_landmark_3d(landmarks, w_idx), waist_yaw)

    se_robot = mp_to_robot_vector(elbow - shoulder)
    ew_robot = mp_to_robot_vector(wrist - elbow)
    se_len = float(np.linalg.norm(se_robot))
    ew_len = float(np.linalg.norm(ew_robot))
    if se_len < MIN_VECTOR_NORM or ew_len < MIN_VECTOR_NORM:
        return dict(default_pose)

    hua = se_robot / se_len
    hfa = ew_robot / ew_len

    alpha = s_sign * _G1_SHOULDER_CANT_RAD
    p_sy = np.array([0.0, s_sign * 0.00624, -0.1032], dtype=float)
    p_el = np.array([0.015783, 0.0, -0.080518], dtype=float)
    f0 = np.array([0.1, s_sign * 0.00188791, -0.01], dtype=float)
    f0 /= float(np.linalg.norm(f0))

    pitch_low, pitch_high = -3.0892, 2.6704
    yaw_low, yaw_high = -2.618, 2.618
    elbow_low, elbow_high = -1.0472, 2.0944

    # Transform desired upper arm vector into canted shoulder_pitch_link frame
    v = _rot_x(-alpha) @ hua

    def _solve_pitch_roll(u_local):
        u_unit = u_local / float(np.linalg.norm(u_local))
        r_amp = float(np.hypot(u_unit[1], u_unit[2]))
        if r_amp < MIN_VECTOR_NORM:
            return 0.0, 0.0
        vy = float(np.clip(v[1], -r_amp + 1e-6, r_amp - 1e-6))
        phi0 = float(np.arctan2(-u_unit[2], u_unit[1]))
        dphi = float(np.arccos(np.clip(vy / r_amp, -1.0, 1.0)))

        candidates = []
        for phi in (phi0 + dphi, phi0 - dphi):
            roll = normalize_angle(phi + alpha)
            w = _rot_x(phi) @ u_unit
            p = float(np.arctan2(w[2] * v[0] - w[0] * v[2], w[0] * v[0] + w[2] * v[2]))
            if prev_pitch is not None and np.isfinite(prev_pitch):
                p = min((p, p - 2.0 * np.pi, p + 2.0 * np.pi), key=lambda c: abs(c - prev_pitch))
            penalty = 0.0
            if roll < roll_low or roll > roll_high:
                penalty += 100.0 + min(abs(roll - roll_low), abs(roll - roll_high))
            if p < pitch_low or p > pitch_high:
                penalty += 100.0 + min(abs(p - pitch_low), abs(p - pitch_high))
            if (
                prev_pitch is not None
                and np.isfinite(prev_pitch)
                and prev_roll is not None
                and np.isfinite(prev_roll)
            ):
                dist = 0.4 * abs(p - prev_pitch) + abs(roll - prev_roll)
            else:
                dist = 0.2 * abs(roll) + 0.05 * abs(p)
                if abs(p) > 2.2:
                    dist += 0.5 * (abs(p) - 2.2)
            candidates.append((penalty + dist, p, roll))
        candidates.sort(key=lambda item: item[0])
        _, best_p, best_r = candidates[0]
        return (
            float(np.clip(best_p, pitch_low, pitch_high)),
            float(np.clip(best_r, roll_low, roll_high)),
        )

    def _solve_yaw_elbow(p, r, u_local):
        phi = r - alpha
        R_sr = _rot_x(alpha) @ _rot_y(p) @ _rot_x(phi)
        f_loc = R_sr.T @ hfa
        u_unit = u_local / float(np.linalg.norm(u_local))
        interior = float(np.arccos(np.clip(np.dot(-u_unit, f_loc), -1.0, 1.0)))
        # Attenuate shoulder_yaw cleanly toward 0 when arm is near straight extension (singular azimuth)
        ext_w = float(np.clip((np.pi - interior - np.radians(15.0)) / np.radians(20.0), 0.0, 1.0))
        r_xy = float(np.hypot(f_loc[0], f_loc[1]))
        if r_xy < 0.05:
            y = 0.0
        else:
            raw_y = normalize_angle(float(np.arctan2(f_loc[1], f_loc[0]) - np.arctan2(f0[1], f0[0])))
            y = float(np.clip(raw_y * ext_w, yaw_low, yaw_high))
        f2 = _rot_z(-y) @ f_loc
        eb = float(np.arctan2(f0[2] * f2[0] - f0[0] * f2[2], f0[0] * f2[0] + f0[2] * f2[2]))
        return y, float(np.clip(eb, elbow_low, elbow_high))

    u0 = p_sy + p_el
    shoulder_pitch, shoulder_roll = _solve_pitch_roll(u0)
    shoulder_yaw, elbow_joint = _solve_yaw_elbow(shoulder_pitch, shoulder_roll, u0)

    # 1-step refinement accounting for elbow link X-offset rotation under shoulder_yaw
    if abs(shoulder_yaw) > 1e-4:
        u_yaw = p_sy + (_rot_z(shoulder_yaw) @ p_el)
        shoulder_pitch, shoulder_roll = _solve_pitch_roll(u_yaw)
        shoulder_yaw, elbow_joint = _solve_yaw_elbow(shoulder_pitch, shoulder_roll, u_yaw)

    prefix = side
    return {
        f"{prefix}_shoulder_pitch_joint": shoulder_pitch,
        f"{prefix}_shoulder_roll_joint": shoulder_roll,
        f"{prefix}_shoulder_yaw_joint": shoulder_yaw,
        f"{prefix}_elbow_joint": elbow_joint,
        f"{prefix}_wrist_roll_joint": 0.0,
    }


def compute_raw_arm_angles(landmarks, prev_pitch=None, waist_yaw=0.0, prev_roll=None):
    """Compute uncalibrated G1 right-arm joint angles from 3D MediaPipe landmarks."""
    return _compute_raw_arm_angles_for_side(
        landmarks, side="right", prev_pitch=prev_pitch, prev_roll=prev_roll, waist_yaw=waist_yaw
    )


def compute_raw_left_arm_angles(landmarks, prev_pitch=None, waist_yaw=0.0, prev_roll=None):
    """Compute uncalibrated G1 left-arm joint angles from 3D MediaPipe landmarks."""
    return _compute_raw_arm_angles_for_side(
        landmarks, side="left", prev_pitch=prev_pitch, prev_roll=prev_roll, waist_yaw=waist_yaw
    )


# ===================== LEG ANGLE COMPUTATION =====================
def compute_raw_leg_angles(landmarks, side="right", waist_yaw=0.0):
    """
    Compute uncalibrated G1 leg joint angles from 3D MediaPipe landmarks.

    Kinematics match assets/g1_23dof.xml:
    For RIGHT leg (mirrored webcam: landmarks 23, 25, 27):
      - right_hip_pitch_joint (axis +Y): 0 = leg down (-Z), negative = raise forward (+X).
      - right_hip_roll_joint  (axis +X): 0 = leg down (-Z), NEGATIVE = abduct right (-Y), range [-2.967, +0.524].
      - right_hip_yaw_joint   (axis +Z): fixed to 0.0 (unobservable, keep neutral).
      - right_knee_joint      (axis +Y): 0 = straight, positive = flexion (bent).
      - right_ankle_pitch_joint (axis +Y): fixed to 0.0 (neutral).
      - right_ankle_roll_joint  (axis +X): fixed to 0.0 (neutral).

    For LEFT leg (mirrored webcam: landmarks 24, 26, 28):
      - left_hip_pitch_joint (axis +Y): 0 = leg down (-Z), negative = raise forward (+X).
      - left_hip_roll_joint  (axis +X): 0 = leg down (-Z), POSITIVE = abduct left (+Y), range [-0.524, +2.967].
      - left_hip_yaw_joint   (axis +Z): fixed to 0.0 (unobservable, keep neutral).
      - left_knee_joint      (axis +Y): 0 = straight, positive = flexion (bent).
      - left_ankle_pitch_joint (axis +Y): fixed to 0.0 (neutral).
      - left_ankle_roll_joint  (axis +X): fixed to 0.0 (neutral).

    Args:
        landmarks: MediaPipe world landmarks
        side: "right" or "left"
        waist_yaw: Torso yaw angle (radians) to compensate for (+left / CCW from above).
    """
    if side == "right":
        hip_idx, knee_idx, ankle_idx = RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE
        hip_pitch_name = "right_hip_pitch_joint"
        hip_roll_name = "right_hip_roll_joint"
        hip_yaw_name = "right_hip_yaw_joint"
        knee_name = "right_knee_joint"
        ankle_pitch_name = "right_ankle_pitch_joint"
        ankle_roll_name = "right_ankle_roll_joint"
        vectors_valid = are_leg_vectors_valid
    else:
        hip_idx, knee_idx, ankle_idx = LEFT_HIP, LEFT_KNEE, LEFT_ANKLE
        hip_pitch_name = "left_hip_pitch_joint"
        hip_roll_name = "left_hip_roll_joint"
        hip_yaw_name = "left_hip_yaw_joint"
        knee_name = "left_knee_joint"
        ankle_pitch_name = "left_ankle_pitch_joint"
        ankle_roll_name = "left_ankle_roll_joint"
        vectors_valid = are_left_leg_vectors_valid

    if not vectors_valid(landmarks):
        return {
            hip_pitch_name: LEG_NEUTRAL_HIP_PITCH,
            hip_roll_name: LEG_NEUTRAL_HIP_ROLL,
            hip_yaw_name: LEG_NEUTRAL_HIP_YAW,
            knee_name: LEG_NEUTRAL_KNEE,
            ankle_pitch_name: LEG_NEUTRAL_ANKLE_PITCH,
            ankle_roll_name: LEG_NEUTRAL_ANKLE_ROLL,
        }

    hip = compensate_torso_yaw(get_landmark_3d(landmarks, hip_idx), waist_yaw)
    knee = compensate_torso_yaw(get_landmark_3d(landmarks, knee_idx), waist_yaw)
    ankle = compensate_torso_yaw(get_landmark_3d(landmarks, ankle_idx), waist_yaw)

    # Thigh vector (hip -> knee) in robot coordinates
    thigh_robot = mp_to_robot_vector(knee - hip)
    thigh_norm = float(np.linalg.norm(thigh_robot))
    if thigh_norm < MIN_VECTOR_NORM:
        return {
            hip_pitch_name: LEG_NEUTRAL_HIP_PITCH,
            hip_roll_name: LEG_NEUTRAL_HIP_ROLL,
            hip_yaw_name: LEG_NEUTRAL_HIP_YAW,
            knee_name: LEG_NEUTRAL_KNEE,
            ankle_pitch_name: LEG_NEUTRAL_ANKLE_PITCH,
            ankle_roll_name: LEG_NEUTRAL_ANKLE_ROLL,
        }

    u_thigh = thigh_robot / thigh_norm
    ux, uy, uz = float(u_thigh[0]), float(u_thigh[1]), float(u_thigh[2])
    r_xz = float(np.hypot(ux, uz))

    # Hip roll: right-hand rule around +X_robot rotates downward leg (-Z) toward left (+Y_robot).
    # Therefore +uy (+Y_robot, left) -> positive roll (abduct left), -uy (-Y_robot, right) -> negative roll (abduct right),
    # matching both left_hip_roll_joint [-0.52, +2.97] and right_hip_roll_joint [-2.97, +0.52] in XML.
    hip_roll = float(np.arctan2(uy, r_xz))

    # Hip pitch: angle from vertical (-Z) toward forward (+X)
    # Negative pitch = leg raised forward
    if r_xz < MIN_VECTOR_NORM:
        hip_pitch = 0.0
    else:
        hip_pitch = float(np.arctan2(-ux, -uz))

    # Clamp to conservative tracking limits
    hip_pitch = float(np.clip(hip_pitch, -LEG_HIP_PITCH_LIMIT, LEG_HIP_PITCH_LIMIT))
    hip_roll = float(np.clip(hip_roll, -LEG_HIP_ROLL_LIMIT, LEG_HIP_ROLL_LIMIT))

    # Knee flexion: interior angle at knee between thigh and shank
    # Straight leg = pi (180 deg) -> knee joint = 0.0
    # Bent knee = smaller angle -> positive knee joint
    shank_robot = mp_to_robot_vector(ankle - knee)
    shank_norm = float(np.linalg.norm(shank_robot))
    if shank_norm < MIN_VECTOR_NORM:
        knee_joint = 0.0
    else:
        u_shank = shank_robot / shank_norm
        # Interior angle between -thigh and shank (both pointing away from knee)
        cos_angle = float(np.clip(np.dot(-u_thigh, u_shank), -1.0, 1.0))
        knee_interior = float(np.arccos(cos_angle))
        # Map: straight (pi) -> 0.0, bent (pi/2) -> ~1.57
        knee_joint = float(np.pi - knee_interior)
        knee_joint = float(np.clip(knee_joint, 0.0, LEG_KNEE_LIMIT))

    # Hip yaw, ankle pitch, ankle roll kept at neutral for now
    return {
        hip_pitch_name: hip_pitch,
        hip_roll_name: hip_roll,
        hip_yaw_name: LEG_NEUTRAL_HIP_YAW,
        knee_name: knee_joint,
        ankle_pitch_name: LEG_NEUTRAL_ANKLE_PITCH,
        ankle_roll_name: LEG_NEUTRAL_ANKLE_ROLL,
    }


def apply_leg_calibration_and_limits(raw_leg_angles, joint_ranges, neutral_offsets=None):
    """Apply calibration offsets and clip leg joint targets to MJCF ranges.

    Supports right-leg-only, left-leg-only, or bilateral raw_leg_angles inputs.
    Hip yaw, ankle pitch, ankle roll are forced to 0.0 (neutral).
    """
    offsets = neutral_offsets if neutral_offsets is not None else {}
    targets = {}

    for leg_joints in (RIGHT_LEG_JOINTS, LEFT_LEG_JOINTS):
        if not any(name in raw_leg_angles for name in leg_joints):
            continue
        for name in leg_joints:
            if name in (leg_joints[2], leg_joints[4], leg_joints[5]):  # hip_yaw, ankle_pitch, ankle_roll
                targets[name] = 0.0
                continue
            if name not in raw_leg_angles:
                continue
            calibrated = float(raw_leg_angles[name]) - float(offsets.get(name, 0.0))
            low, high = joint_ranges[name]
            targets[name] = float(np.clip(calibrated, low, high))

    return targets


def map_legs_to_joints(landmarks, joint_ranges, neutral_offsets=None, waist_yaw=0.0):
    """Map 3D MediaPipe landmarks to calibrated, joint-limit-clamped G1 leg targets (both legs)."""
    raw_right = compute_raw_leg_angles(landmarks, side="right", waist_yaw=waist_yaw)
    raw_left = compute_raw_leg_angles(landmarks, side="left", waist_yaw=waist_yaw)
    raw_angles = {**raw_right, **raw_left}
    return apply_leg_calibration_and_limits(raw_angles, joint_ranges, neutral_offsets=neutral_offsets)


def apply_calibration_and_limits(raw_angles, joint_ranges, neutral_offsets=None):
    """Subtract calibration offsets, force unobservable joints to 0, and clip to MJCF ranges.

    Supports right-arm-only, left-arm-only, or bilateral raw_angles inputs.
    """
    offsets = neutral_offsets if neutral_offsets is not None else DEFAULT_CALIBRATION_OFFSETS
    targets = {}

    side_specs = (
        (
            RIGHT_ARM_JOINTS,
            RIGHT_GRIPPER_JOINTS,
            ("right_wrist_roll_joint",),
        ),
        (
            LEFT_ARM_JOINTS,
            LEFT_GRIPPER_JOINTS,
            ("left_wrist_roll_joint",),
        ),
    )

    for arm_joints, gripper_joints, unobservable_joints in side_specs:
        if not any(name in raw_angles for name in arm_joints + gripper_joints):
            continue
        for name in arm_joints:
            if name in unobservable_joints:
                targets[name] = 0.0
                continue
            if name not in raw_angles:
                continue
            calibrated = float(raw_angles[name]) - float(offsets.get(name, 0.0))
            low, high = joint_ranges[name]
            targets[name] = float(np.clip(calibrated, low, high))
        for name in gripper_joints:
            calibrated = float(raw_angles.get(name, GRIPPER_OPEN_POS)) - float(offsets.get(name, 0.0))
            low, high = joint_ranges[name]
            targets[name] = float(np.clip(calibrated, low, high))

    return targets


def map_pose_to_joints(
    landmarks,
    joint_ranges,
    neutral_offsets=None,
    prev_pitch=None,
    prev_left_pitch=None,
    waist_yaw=0.0,
    prev_roll=None,
    prev_left_roll=None,
):
    """Map 3D MediaPipe landmarks to calibrated, joint-limit-clamped G1 right-arm + left-arm targets."""
    raw_right = compute_raw_arm_angles(
        landmarks, prev_pitch=prev_pitch, waist_yaw=waist_yaw, prev_roll=prev_roll
    )
    raw_left = compute_raw_left_arm_angles(
        landmarks, prev_pitch=prev_left_pitch, waist_yaw=waist_yaw, prev_roll=prev_left_roll
    )
    raw_angles = {**raw_right, **raw_left}
    return apply_calibration_and_limits(raw_angles, joint_ranges, neutral_offsets=neutral_offsets)


# ===================== CALIBRATION I/O =====================
def compute_calibration_offsets(landmarks, waist_yaw=0.0):
    """Compute neutral pose offsets from a natural hanging-arm pose.

    Shoulder pitch/roll map natural hanging -> 0.0 rad.
    Elbow maps natural hanging -> G1_NEUTRAL_RIGHT_ELBOW (~1.25 rad), because 0.0 rad
    on the G1 elbow is a ~100 deg forward bend rather than a hanging arm.
    Yaw and wrist roll remain 0.0 in Part 1.
    Gripper joints have 0.0 offset (open position at neutral).
    Computes offsets for BOTH left and right arms.

    Args:
        landmarks: MediaPipe world landmarks
        waist_yaw: Torso yaw angle (radians) to compensate for. Positive = torso rotated right.
    """
    raw_right = compute_raw_arm_angles(landmarks, waist_yaw=waist_yaw)
    raw_left = compute_raw_left_arm_angles(landmarks, waist_yaw=waist_yaw)
    return {
        "right_shoulder_pitch_joint": float(raw_right["right_shoulder_pitch_joint"]),
        "right_shoulder_roll_joint": float(raw_right["right_shoulder_roll_joint"]),
        "right_shoulder_yaw_joint": 0.0,
        "right_elbow_joint": float(raw_right["right_elbow_joint"] - G1_NEUTRAL_RIGHT_ELBOW),
        "right_wrist_roll_joint": 0.0,
        "right_dex1_finger_joint_1": 0.0,
        "right_dex1_finger_joint_2": 0.0,
        "left_shoulder_pitch_joint": float(raw_left["left_shoulder_pitch_joint"]),
        "left_shoulder_roll_joint": float(raw_left["left_shoulder_roll_joint"]),
        "left_shoulder_yaw_joint": 0.0,
        "left_elbow_joint": float(raw_left["left_elbow_joint"] - G1_NEUTRAL_RIGHT_ELBOW),
        "left_wrist_roll_joint": 0.0,
        "left_dex1_finger_joint_1": 0.0,
        "left_dex1_finger_joint_2": 0.0,
    }


def load_calibration(calibration_file=CALIBRATION_FILE):
    """Load neutral pose offsets from JSON, safely falling back to zero offsets on error."""
    offsets = dict(DEFAULT_CALIBRATION_OFFSETS)
    if not os.path.exists(calibration_file):
        print(f"[CALIBRATION] No calibration file at {calibration_file}; using zero offsets.")
        return offsets

    try:
        with open(calibration_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("Calibration JSON root must be an object/dict")

        for name in ("right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_joint",
                     "right_dex1_finger_joint_1", "right_dex1_finger_joint_2",
                     "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_elbow_joint",
                     "left_dex1_finger_joint_1", "left_dex1_finger_joint_2"):
            if name in data:
                val = float(data[name])
                if not np.isfinite(val):
                    raise ValueError(f"Non-finite value for {name}: {val}")
                offsets[name] = val

        print(f"[CALIBRATION] Loaded calibration from {calibration_file}")
        for name in ALL_CONTROL_JOINTS:
            val = offsets[name]
            print(f"  {name}: {val:+.3f} rad ({np.degrees(val):+.1f} deg)")
        return offsets
    except Exception as exc:
        print(f"[CALIBRATION] Invalid calibration file at {calibration_file} ({exc}); using zero offsets.")
        return dict(DEFAULT_CALIBRATION_OFFSETS)


def save_calibration(offsets, calibration_file=CALIBRATION_FILE):
    """Save neutral pose offsets to JSON, creating parent directories automatically."""
    clean_offsets = dict(DEFAULT_CALIBRATION_OFFSETS)
    for name in ("right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_joint",
                 "right_dex1_finger_joint_1", "right_dex1_finger_joint_2",
                 "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_elbow_joint",
                 "left_dex1_finger_joint_1", "left_dex1_finger_joint_2"):
        val = float(offsets.get(name, 0.0))
        if not np.isfinite(val):
            print(f"[CALIBRATION] Failed to save: non-finite offset for {name}")
            return False
        clean_offsets[name] = val

    try:
        abs_file = os.path.abspath(calibration_file)
        os.makedirs(os.path.dirname(abs_file), exist_ok=True)
        with open(abs_file, "w", encoding="utf-8") as f:
            json.dump(clean_offsets, f, indent=2)
        print(f"[CALIBRATION] Saved calibration to {abs_file}")
        for name in ALL_CONTROL_JOINTS:
            val = clean_offsets[name]
            print(f"  {name}: {val:+.3f} rad ({np.degrees(val):+.1f} deg)")
        return True
    except Exception as exc:
        print(f"[CALIBRATION] Failed to save calibration to {calibration_file}: {exc}")
        return False
