"""
Shared constants, MuJoCo G1 controller, 3D pose-to-joint mapping, and calibration utilities
for CameraBot Part 1.
"""
import json
import os
import urllib.request

import mujoco
import numpy as np

# ===================== PROJECT PATHS =====================
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
MODEL_PATH = os.path.join(PROJECT_ROOT, "assets", "g1_23dof.xml")
MEDIAPIPE_MODEL_PATH = os.path.join(SCRIPTS_DIR, "pose_landmarker_lite.task")
CALIBRATION_FILE = os.path.join(PROJECT_ROOT, "config", "neutral_pose.json")
RECORDINGS_DIR = os.path.join(PROJECT_ROOT, "recordings")

MEDIAPIPE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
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

# MediaPipe hip landmarks for waist tracking (mirrored webcam swaps anatomical L/R like shoulders)
RIGHT_HIP = 23
LEFT_HIP = 24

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

# Waist tracking constants
WAIST_YAW_LIMIT = 1.0          # Conservative limit (MJCF allows ±2.618)
WAIST_DEADBAND = 0.05          # rad (~3 deg)
WAIST_EMA_ALPHA = 0.25         # Smoothing factor
WAIST_MAX_SPEED = 2.0          # rad/s maximum angular speed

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
    "right_wrist_roll_joint": 0.0,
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
    "left_wrist_roll_joint": 0.0,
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


def ensure_pose_landmarker_model(model_path=MEDIAPIPE_MODEL_PATH):
    """Return absolute path to the MediaPipe pose landmarker model, downloading if missing."""
    abs_path = os.path.abspath(model_path)
    if os.path.exists(abs_path) and os.path.getsize(abs_path) > 0:
        return abs_path

    tmp_path = f"{abs_path}.tmp"
    try:
        parent_dir = os.path.dirname(abs_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        print(f"Downloading MediaPipe model to: {abs_path}")
        urllib.request.urlretrieve(MEDIAPIPE_MODEL_URL, tmp_path)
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
    Compute torso yaw (twist) from MediaPipe world landmarks.

    Uses shoulder line (landmarks 11, 12) and hip line (landmarks 23, 24).
    Returns torso twist in radians (shoulder_angle - hip_angle), normalized to [-pi, pi],
    matching MuJoCo waist_yaw_joint (+Z up: positive = torso rotated left / CCW from above).
    Returns None if landmarks are missing, invisible, or collinear/degenerate.
    """
    if world_landmarks is None or len(world_landmarks) < 33:
        return None

    # Get shoulder and hip landmarks
    # Note: webcam frame is horizontally mirrored (cv2.flip(frame, 1)):
    #   landmark 11 = user's right shoulder, landmark 12 = user's left shoulder
    #   landmark 23 = user's right hip,      landmark 24 = user's left hip
    lm_r_shoulder = world_landmarks[RIGHT_SHOULDER]   # 11
    lm_l_shoulder = world_landmarks[LEFT_SHOULDER]    # 12
    lm_r_hip = world_landmarks[RIGHT_HIP]             # 23
    lm_l_hip = world_landmarks[LEFT_HIP]              # 24

    # Check visibility
    for lm in (lm_r_shoulder, lm_l_shoulder, lm_l_hip, lm_r_hip):
        vis = getattr(lm, "visibility", None)
        if vis is None or not np.isfinite(vis) or vis < min_visibility:
            return None
        if lm.x is None or lm.y is None or lm.z is None:
            return None
        if not (np.isfinite(lm.x) and np.isfinite(lm.y) and np.isfinite(lm.z)):
            return None

    # Vectors pointing from user's left side to user's right side (+X_mp at neutral)
    shoulder_vec = np.array([
        lm_r_shoulder.x - lm_l_shoulder.x,
        lm_r_shoulder.y - lm_l_shoulder.y,
        lm_r_shoulder.z - lm_l_shoulder.z,
    ], dtype=float)

    hip_vec = np.array([
        lm_r_hip.x - lm_l_hip.x,
        lm_r_hip.y - lm_l_hip.y,
        lm_r_hip.z - lm_l_hip.z,
    ], dtype=float)

    # Check for near-zero vectors in horizontal X-Z plane
    shoulder_norm = float(np.linalg.norm([shoulder_vec[0], shoulder_vec[2]]))
    hip_norm = float(np.linalg.norm([hip_vec[0], hip_vec[2]]))
    if shoulder_norm < MIN_VECTOR_NORM or hip_norm < MIN_VECTOR_NORM:
        return None

    # Mirrored MediaPipe world frame (matches mp_to_robot_vector):
    #   +x_mp: user's right side, +y_mp: down, -z_mp: forward toward camera (+z_mp away)
    # Turning left (+Z_robot) moves right side forward (-z_mp) and left side back (+z_mp),
    # so atan2(-vec_z, vec_x) gives positive yaw for left turn and negative yaw for right turn.
    shoulder_angle = float(np.arctan2(-shoulder_vec[2], shoulder_vec[0]))
    hip_angle = float(np.arctan2(-hip_vec[2], hip_vec[0]))

    twist = normalize_angle(shoulder_angle - hip_angle)
    return twist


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

    def apply_controls(self, right_arm_targets, left_arm_targets=None, waist_target=None):
        """Apply independent PD control to arms, grippers, optional waist yaw, and standing stabilization."""
        if left_arm_targets is None:
            left_arm_targets = DEFAULT_LEFT_ARM_STANDING

        active_waist = waist_target is not None and np.isfinite(waist_target)

        for name, target in self.standing_targets.items():
            # Skip gripper joints (controlled via arm targets) and actively tracked waist
            if name in RIGHT_GRIPPER_JOINTS or name in LEFT_GRIPPER_JOINTS:
                continue
            if active_waist and name == WAIST_YAW_JOINT:
                continue
            self._apply_pd(name, target, STABILIZED_KP[name], STABILIZED_KD[name])

        if active_waist:
            self._apply_pd(
                WAIST_YAW_JOINT,
                float(waist_target),
                STABILIZED_KP[WAIST_YAW_JOINT],
                STABILIZED_KD[WAIST_YAW_JOINT],
            )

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

    def step(self, right_arm_targets, left_arm_targets=None, waist_target=None):
        """Apply controls and advance MuJoCo physics by one step."""
        self.apply_controls(right_arm_targets, left_arm_targets, waist_target=waist_target)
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


def compute_raw_arm_angles(landmarks, prev_pitch=None, waist_yaw=0.0):
    """Compute uncalibrated G1 right-arm joint angles from 3D MediaPipe landmarks.

    Kinematics match assets/g1_23dof.xml:
      - right_shoulder_pitch_joint (axis +Y): 0 = arm down (-Z), negative = raise forward (+X).
      - right_shoulder_roll_joint  (axis +X): 0 = arm down (-Z), negative = raise sideways right (-Y).
      - right_shoulder_yaw_joint   (axis +Z): fixed to 0.0 in Part 1 (unobservable from 3 landmarks).
      - right_elbow_joint          (axis +Y): +1.386 = straight arm, 0.0 = ~100 deg bent, negative = flexed.
      - right_wrist_roll_joint     (axis +X): fixed to 0.0 in Part 1 (unobservable from 3 landmarks).

    Args:
        landmarks: MediaPipe world landmarks
        prev_pitch: Previous shoulder pitch for continuity
        waist_yaw: Torso yaw angle (radians) to compensate for (+left / CCW from above).
                   Rotates shoulder/elbow/wrist into torso-relative frame before computing arm angles.
    """
    if not are_arm_vectors_valid(landmarks):
        return dict(DEFAULT_RIGHT_ARM_HANGING)

    shoulder = compensate_torso_yaw(get_landmark_3d(landmarks, RIGHT_SHOULDER), waist_yaw)
    elbow = compensate_torso_yaw(get_landmark_3d(landmarks, RIGHT_ELBOW), waist_yaw)
    wrist = compensate_torso_yaw(get_landmark_3d(landmarks, RIGHT_WRIST), waist_yaw)

    se_robot = mp_to_robot_vector(elbow - shoulder)
    se_norm_len = float(np.linalg.norm(se_robot))
    if se_norm_len < MIN_VECTOR_NORM:
        return dict(DEFAULT_RIGHT_ARM_HANGING)

    u = se_robot / se_norm_len
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    r_xz = float(np.hypot(ux, uz))

    # Shoulder roll: angle away from sagittal (X-Z) plane toward -Y (negative = abduction).
    shoulder_roll = float(np.arctan2(uy, r_xz))

    # When raising the arm sideways above shoulder height (uz > 0, uy < 0, |ux| < |uy|),
    # smoothly continue roll past -pi/2 so pitch does not jump by +/-180 deg.
    if uz > 0.0 and uy < 0.0 and abs(ux) < abs(uy):
        w_lat = float(np.clip(1.0 - abs(ux) / (abs(uy) + 1e-6), 0.0, 1.0))
        roll_lat = float(np.arctan2(uy, -uz))
        shoulder_roll = w_lat * roll_lat + (1.0 - w_lat) * shoulder_roll

    # Shoulder pitch: angle from hanging straight down (-Z) toward forward (+X).
    # Negative pitch raises the arm forward, matching right-hand rule around +Y.
    if r_xz < MIN_VECTOR_NORM:
        shoulder_pitch = 0.0
    else:
        if shoulder_roll < -np.pi / 2.0:
            raw_pitch = float(np.arctan2(ux, uz))
        elif uz > 0.85 and abs(ux) < 0.05:
            # Guard against +/-pi flip from -0.0/+0.0 when arm points nearly straight overhead.
            raw_pitch = -np.pi
        else:
            raw_pitch = float(np.arctan2(-ux, -uz))

        if prev_pitch is not None:
            candidates = (raw_pitch, raw_pitch - 2.0 * np.pi, raw_pitch + 2.0 * np.pi)
            raw_pitch = min(candidates, key=lambda c: abs(c - prev_pitch))

        # Attenuate pitch near sideways gimbal axis (r_xz -> 0) so landmark noise cannot spin pitch.
        singularity_weight = float(np.clip((r_xz - 0.15) / 0.35, 0.0, 1.0))
        shoulder_pitch = raw_pitch * singularity_weight

    # Elbow interior angle: pi (180 deg) when straight -> +1.386 rad on G1; pi/2 (90 deg) -> -0.185 rad.
    elbow_interior = calculate_angle(shoulder, elbow, wrist)
    elbow_joint = float(elbow_interior - ELBOW_STRAIGHT_OFFSET)

    return {
        "right_shoulder_pitch_joint": shoulder_pitch,
        "right_shoulder_roll_joint": shoulder_roll,
        "right_shoulder_yaw_joint": 0.0,
        "right_elbow_joint": elbow_joint,
        "right_wrist_roll_joint": 0.0,
    }


def compute_raw_left_arm_angles(landmarks, prev_pitch=None, waist_yaw=0.0):
    """Compute uncalibrated G1 left-arm joint angles from 3D MediaPipe landmarks.

    Uses anatomical-left landmarks (12, 14, 16) which appear on the LEFT side
    of the mirrored webcam image.

    Kinematics match assets/g1_23dof.xml (mirrored from right arm):
      - left_shoulder_pitch_joint (axis +Y): 0 = arm down (-Z), negative = raise forward (+X).
      - left_shoulder_roll_joint  (axis +X): 0 = arm down (-Z), POSITIVE = raise sideways left (+Y).
      - left_shoulder_yaw_joint   (axis +Z): fixed to 0.0 (unobservable from 3 landmarks).
      - left_elbow_joint          (axis +Y): +1.386 = straight arm, 0.0 = ~100 deg bent, negative = flexed.
      - left_wrist_roll_joint     (axis +X): fixed to 0.0 (unobservable from 3 landmarks).

    Args:
        landmarks: MediaPipe world landmarks
        prev_pitch: Previous shoulder pitch for continuity
        waist_yaw: Torso yaw angle (radians) to compensate for (+left / CCW from above).
                   Rotates shoulder/elbow/wrist into torso-relative frame before computing arm angles.
    """
    if not are_left_arm_vectors_valid(landmarks):
        return dict(DEFAULT_LEFT_ARM_HANGING)

    shoulder = compensate_torso_yaw(get_landmark_3d(landmarks, LEFT_SHOULDER), waist_yaw)
    elbow = compensate_torso_yaw(get_landmark_3d(landmarks, LEFT_ELBOW), waist_yaw)
    wrist = compensate_torso_yaw(get_landmark_3d(landmarks, LEFT_WRIST), waist_yaw)

    se_robot = mp_to_robot_vector(elbow - shoulder)
    se_norm_len = float(np.linalg.norm(se_robot))
    if se_norm_len < MIN_VECTOR_NORM:
        return dict(DEFAULT_LEFT_ARM_HANGING)

    u = se_robot / se_norm_len
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    r_xz = float(np.hypot(ux, uz))

    # Left shoulder roll: angle away from sagittal (X-Z) plane toward +Y (positive = abduction).
    # This is MIRRORED from right arm: right uses negative for side raise, left uses positive.
    shoulder_roll = float(np.arctan2(uy, r_xz))

    # When raising the arm sideways above shoulder height (uz > 0, uy > 0, |ux| < |uy|),
    # smoothly continue roll past +pi/2 so pitch does not jump by +/-180 deg.
    if uz > 0.0 and uy > 0.0 and abs(ux) < abs(uy):
        w_lat = float(np.clip(1.0 - abs(ux) / (abs(uy) + 1e-6), 0.0, 1.0))
        roll_lat = float(np.arctan2(uy, -uz))
        shoulder_roll = w_lat * roll_lat + (1.0 - w_lat) * shoulder_roll

    # Shoulder pitch: same as right arm (negative raises forward)
    if r_xz < MIN_VECTOR_NORM:
        shoulder_pitch = 0.0
    else:
        if shoulder_roll > np.pi / 2.0:
            raw_pitch = float(np.arctan2(ux, uz))
        elif uz > 0.85 and abs(ux) < 0.05:
            raw_pitch = -np.pi
        else:
            raw_pitch = float(np.arctan2(-ux, -uz))

        if prev_pitch is not None:
            candidates = (raw_pitch, raw_pitch - 2.0 * np.pi, raw_pitch + 2.0 * np.pi)
            raw_pitch = min(candidates, key=lambda c: abs(c - prev_pitch))

        singularity_weight = float(np.clip((r_xz - 0.15) / 0.35, 0.0, 1.0))
        shoulder_pitch = raw_pitch * singularity_weight

    # Elbow interior angle: same as right arm
    elbow_interior = calculate_angle(shoulder, elbow, wrist)
    elbow_joint = float(elbow_interior - ELBOW_STRAIGHT_OFFSET)

    return {
        "left_shoulder_pitch_joint": shoulder_pitch,
        "left_shoulder_roll_joint": shoulder_roll,
        "left_shoulder_yaw_joint": 0.0,
        "left_elbow_joint": elbow_joint,
        "left_wrist_roll_joint": 0.0,
    }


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
            ("right_shoulder_yaw_joint", "right_wrist_roll_joint"),
        ),
        (
            LEFT_ARM_JOINTS,
            LEFT_GRIPPER_JOINTS,
            ("left_shoulder_yaw_joint", "left_wrist_roll_joint"),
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


def map_pose_to_joints(landmarks, joint_ranges, neutral_offsets=None, prev_pitch=None, prev_left_pitch=None, waist_yaw=0.0):
    """Map 3D MediaPipe landmarks to calibrated, joint-limit-clamped G1 right-arm + left-arm targets."""
    raw_right = compute_raw_arm_angles(landmarks, prev_pitch=prev_pitch, waist_yaw=waist_yaw)
    raw_left = compute_raw_left_arm_angles(landmarks, prev_pitch=prev_left_pitch, waist_yaw=waist_yaw)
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
