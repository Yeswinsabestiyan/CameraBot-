"""
Step 4-7: Webcam pose tracking -> MuJoCo G1 right arm control
- OpenCV + MediaPipe Pose for human pose detection
- Calculate robot joint angles from human pose
- Send commands to MuJoCo at ~30Hz with smoothing
- Step 7: Neutral pose calibration - map arm-at-side to comfortable joint positions
"""
import cv2
import mediapipe as mp
import numpy as np
import time
import os
import json
import urllib.request
import threading
import queue

import mujoco
import mujoco.viewer

# MediaPipe 1.x Tasks API
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision import PoseLandmarksConnections

# ===================== MEDIAPIPE POSE SETUP =====================
RIGHT_SHOULDER = 11
RIGHT_ELBOW = 13
RIGHT_WRIST = 15
LEFT_SHOULDER = 12
LEFT_ELBOW = 14
LEFT_WRIST = 16

# ===================== CALIBRATION SETUP =====================
CALIBRATION_FILE = os.path.join(os.path.dirname(__file__), "..", "config", "neutral_pose.json")
CALIBRATION_FILE = os.path.abspath(CALIBRATION_FILE)

# Calibration state
neutral_offsets = {
    "right_shoulder_pitch_joint": 0.0,
    "right_shoulder_roll_joint": 0.0,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 0.0,
    "right_wrist_roll_joint": 0.0,
}
calibration_mode = False
calibration_landmarks = None


def load_calibration():
    """Load neutral pose offsets from config file."""
    global neutral_offsets
    if os.path.exists(CALIBRATION_FILE):
        try:
            with open(CALIBRATION_FILE, 'r') as f:
                data = json.load(f)
                for name in neutral_offsets:
                    if name in data:
                        neutral_offsets[name] = float(data[name])
            print(f"Loaded calibration from {CALIBRATION_FILE}")
            for name, val in neutral_offsets.items():
                print(f"  {name}: {val:.3f} rad ({np.degrees(val):.1f}°)")
        except Exception as e:
            print(f"Failed to load calibration: {e}")
    else:
        print(f"No calibration file found at {CALIBRATION_FILE}, using zero offsets")


def save_calibration():
    """Save neutral pose offsets to config file."""
    try:
        with open(CALIBRATION_FILE, 'w') as f:
            json.dump(neutral_offsets, f, indent=2)
        print(f"Saved calibration to {CALIBRATION_FILE}")
        for name, val in neutral_offsets.items():
            print(f"  {name}: {val:.3f} rad ({np.degrees(val):.1f}°)")
    except Exception as e:
        print(f"Failed to save calibration: {e}")


def check_landmark_visibility(landmarks):
    """Check if right arm landmarks have sufficient visibility."""
    return (landmarks[RIGHT_SHOULDER].visibility > 0.5 and
            landmarks[RIGHT_ELBOW].visibility > 0.5 and
            landmarks[RIGHT_WRIST].visibility > 0.5)

def calculate_angle(a, b, c):
    """Calculate angle between three points (b is the vertex)."""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    return np.arccos(cosine_angle)

def get_landmark_3d(landmarks, idx):
    lm = landmarks[idx]
    return np.array([lm.x, lm.y, lm.z])

def download_model():
    model_path = 'pose_landmarker_lite.task'
    if not os.path.exists(model_path):
        print(f"Downloading MediaPipe model: {model_path}")
        url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
        urllib.request.urlretrieve(url, model_path)
        print("Model downloaded.")
    return model_path

# ===================== MUJOCO SETUP =====================
model_path = os.path.join(os.path.dirname(__file__), "..", "assets", "g1_23dof.xml")
model_path = os.path.abspath(model_path)

model = mujoco.MjModel.from_xml_path(model_path)
data = mujoco.MjData(model)

# Right arm joint names (matching G1 23-DOF model)
right_arm_joints = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint"
]

joint_ids = {}
actuator_ids = {}
joint_ranges = {}
qpos_indices = {}
qvel_indices = {}
actuator_force_limits = {}

print("\n=== MUJOCO RIGHT ARM JOINTS ===")
for name in right_arm_joints:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    joint_ids[name] = jid
    actuator_ids[name] = aid
    joint_ranges[name] = model.jnt_range[jid].copy()
    qpos_indices[name] = model.jnt_qposadr[jid]
    qvel_indices[name] = model.jnt_dofadr[jid]
    actuator_force_limits[name] = model.jnt_actfrcrange[jid].copy()

    # High stiffness/damping for joint limit enforcement
    model.jnt_stiffness[jid] = 1000.0
    dof_idx = model.jnt_dofadr[jid]
    model.dof_damping[dof_idx] = 10.0

    print(f"  {name}: actuator={aid}, range={joint_ranges[name]}, force_limit={actuator_force_limits[name]}")

# PD controller gains
KP = {
    "right_shoulder_pitch_joint": 200.0,
    "right_shoulder_roll_joint": 200.0,
    "right_shoulder_yaw_joint": 150.0,
    "right_elbow_joint": 200.0,
    "right_wrist_roll_joint": 150.0,
}
KD = {
    "right_shoulder_pitch_joint": 20.0,
    "right_shoulder_roll_joint": 20.0,
    "right_shoulder_yaw_joint": 15.0,
    "right_elbow_joint": 20.0,
    "right_wrist_roll_joint": 15.0,
}

# Initial pose - standing upright
data.qpos[0] = 0.0   # x
data.qpos[1] = 0.0   # y
data.qpos[2] = 0.793 # z (pelvis height)
data.qpos[3] = 1.0   # quat_w
data.qpos[4] = 0.0   # quat_x
data.qpos[5] = 0.0   # quat_y
data.qpos[6] = 0.0   # quat_z
for name in right_arm_joints:
    data.qpos[qpos_indices[name]] = 0.0

mujoco.mj_forward(model, data)

# ===================== POSE TO JOINT MAPPING =====================
# MediaPipe coordinates: x=right, y=down, z=forward (from camera)
# MuJoCo coordinates: x=forward, y=left, z=up (world frame)
#
# Right arm joints:
# - shoulder_pitch: rotation around Y (left/right) - forward/back
# - shoulder_roll:  rotation around X (forward/back) - up/down
# - shoulder_yaw:   rotation around Z (up/down) - twist in/out
# - elbow:          rotation around Y - bend/extend
# - wrist_roll:     rotation around X - roll

def map_pose_to_joints(landmarks):
    """Convert MediaPipe right arm landmarks to G1 joint angles."""
    # Get 3D landmarks (normalized coordinates)
    shoulder = get_landmark_3d(landmarks, RIGHT_SHOULDER)
    elbow = get_landmark_3d(landmarks, RIGHT_ELBOW)
    wrist = get_landmark_3d(landmarks, RIGHT_WRIST)

    # MediaPipe: x=right, y=down, z=forward (from camera)
    # Convert to robot frame: x=forward, y=left, z=up
    # shoulder_to_elbow in MediaPipe coords
    se_mp = elbow - shoulder
    ew_mp = wrist - elbow

    # Convert to robot frame (approximate)
    # MediaPipe x (right) -> robot -y (left)
    # MediaPipe y (down) -> robot -z (up)
    # MediaPipe z (forward) -> robot x (forward)
    se_robot = np.array([se_mp[2], -se_mp[0], -se_mp[1]])
    ew_robot = np.array([ew_mp[2], -ew_mp[0], -ew_mp[1]])

    # Normalize
    se_norm = se_robot / (np.linalg.norm(se_robot) + 1e-6)
    ew_norm = ew_robot / (np.linalg.norm(ew_robot) + 1e-6)

    # Shoulder pitch: angle from vertical (z-axis) in x-z plane
    # Positive = arm forward
    shoulder_pitch = np.arctan2(se_norm[0], se_norm[2])

    # Shoulder roll: angle from vertical in y-z plane
    # Positive = arm up (abduction)
    shoulder_roll = np.arctan2(-se_norm[1], se_norm[2])

    # Shoulder yaw: rotation around arm axis (approximate from elbow position)
    # Positive = twist out (external rotation)
    shoulder_yaw = np.arctan2(se_norm[1], se_norm[0])

    # Elbow angle: angle between upper arm and forearm
    elbow_angle = calculate_angle(shoulder, elbow, wrist)
    # Elbow joint in G1: 0 = straight, positive = bent
    # MediaPipe gives 0-180, we want 0 to ~2.6 rad (150 deg)
    elbow_joint = np.pi - elbow_angle  # 0 when straight, positive when bent

    # Wrist roll: not directly available from 3 landmarks, use elbow-wrist vector roll
    # Approximate: project forearm to horizontal plane
    wrist_roll = np.arctan2(ew_norm[1], ew_norm[0])

    # Raw joint angles before calibration offset
    raw_targets = {
        "right_shoulder_pitch_joint": shoulder_pitch,
        "right_shoulder_roll_joint": shoulder_roll,
        "right_shoulder_yaw_joint": shoulder_yaw,
        "right_elbow_joint": elbow_joint,
        "right_wrist_roll_joint": wrist_roll,
    }

    # Apply calibration offset (neutral pose subtraction)
    joint_targets = {}
    for name in right_arm_joints:
        calibrated_angle = raw_targets[name] - neutral_offsets[name]
        # Apply joint limits
        joint_targets[name] = np.clip(calibrated_angle,
            joint_ranges[name][0], joint_ranges[name][1])

    return joint_targets

def clamp_torque(torque, joint_name):
    low, high = actuator_force_limits[joint_name]
    return np.clip(torque, low, high)

# ===================== THREADED VISION PIPELINE =====================
pose_queue = queue.Queue(maxsize=2)
running = True

def vision_thread():
    """Run MediaPipe pose detection in separate thread."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    model_path = download_model()
    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False
    )

    detector = vision.PoseLandmarker.create_from_options(options)
    frame_timestamp_ms = 0

    while running:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        frame_timestamp_ms += 33
        detection_result = detector.detect_for_video(mp_image, frame_timestamp_ms)

        # Draw on frame for display
        display_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
        if detection_result.pose_landmarks:
            landmarks = detection_result.pose_landmarks[0]
            drawing_utils.draw_landmarks(
                display_frame,
                landmarks,
                connections=PoseLandmarksConnections.POSE_LANDMARKS
            )
            # Highlight right arm
            h, w = display_frame.shape[:2]
            for idx in [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST]:
                lm = landmarks[idx]
                x, y = int(lm.x * w), int(lm.y * h)
                cv2.circle(display_frame, (x, y), 10, (0, 0, 255), -1)

        cv2.imshow('MediaPipe Pose', display_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # Put landmarks in queue for control thread
        if detection_result.pose_landmarks:
            try:
                pose_queue.put_nowait(detection_result.pose_landmarks[0])
            except queue.Full:
                pass  # Drop old frame

    cap.release()
    cv2.destroyAllWindows()
    detector.close()

# ===================== MAIN CONTROL LOOP =====================
# Start vision thread
vision_t = threading.Thread(target=vision_thread, daemon=True)
vision_t.start()

print("\n=== POSE-TO-MUJOCO CONTROL STARTED ===")
print("Controls:")
print("  - Move your right arm in front of webcam")
print("  - Press 'q' in webcam window to quit")
print("  - ESC in MuJoCo viewer to exit")
print("  - C in MuJoCo viewer to calibrate neutral pose (arm at side)")
print()

# Load calibration from file
load_calibration()

# Smoothing: exponential moving average
alpha = 0.3  # smoothing factor (lower = smoother, higher = more responsive)
smoothed_targets = {name: 0.0 for name in right_arm_joints}
last_print = 0

# Viewer key callback
def key_callback(key):
    global running, calibration_mode
    if key == 256:  # ESC
        running = False
        print("\nExiting...")
    elif key == 67:  # C - calibrate
        calibration_mode = True
        print("\n[CALIBRATION] Press 'C' again with arm at side to capture neutral pose...")

with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
    viewer.cam.distance = 2.5
    viewer.cam.azimuth = 90
    viewer.cam.elevation = -15
    viewer.cam.lookat = [0, 0, 1.0]
    viewer.sync()

    while viewer.is_running() and running:
        # Get latest pose from vision thread
        try:
            landmarks = pose_queue.get_nowait()

            # Check visibility
            if (landmarks[RIGHT_SHOULDER].visibility > 0.5 and
                landmarks[RIGHT_ELBOW].visibility > 0.5 and
                landmarks[RIGHT_WRIST].visibility > 0.5):

                # Handle calibration mode
                if calibration_mode:
                    print("\n[CALIBRATION] Capturing neutral pose...")
                    # Compute raw joint angles from current landmarks
                    shoulder = get_landmark_3d(landmarks, RIGHT_SHOULDER)
                    elbow = get_landmark_3d(landmarks, RIGHT_ELBOW)
                    wrist = get_landmark_3d(landmarks, RIGHT_WRIST)

                    se_mp = elbow - shoulder
                    ew_mp = wrist - elbow

                    se_robot = np.array([se_mp[2], -se_mp[0], -se_mp[1]])
                    ew_robot = np.array([ew_mp[2], -ew_mp[0], -ew_mp[1]])

                    se_norm = se_robot / (np.linalg.norm(se_robot) + 1e-6)
                    ew_norm = ew_robot / (np.linalg.norm(ew_robot) + 1e-6)

                    shoulder_pitch = np.arctan2(se_norm[0], se_norm[2])
                    shoulder_roll = np.arctan2(-se_norm[1], se_norm[2])
                    shoulder_yaw = np.arctan2(se_norm[1], se_norm[0])

                    elbow_angle = calculate_angle(shoulder, elbow, wrist)
                    elbow_joint = np.pi - elbow_angle

                    wrist_roll = np.arctan2(ew_norm[1], ew_norm[0])

                    # Store as neutral offsets
                    neutral_offsets["right_shoulder_pitch_joint"] = shoulder_pitch
                    neutral_offsets["right_shoulder_roll_joint"] = shoulder_roll
                    neutral_offsets["right_shoulder_yaw_joint"] = shoulder_yaw
                    neutral_offsets["right_elbow_joint"] = elbow_joint
                    neutral_offsets["right_wrist_roll_joint"] = wrist_roll

                    print("[CALIBRATION] Neutral offsets captured:")
                    for name in right_arm_joints:
                        val = neutral_offsets[name]
                        print(f"  {name}: {val:.3f} rad ({np.degrees(val):.1f}°)")

                    # Save to file
                    save_calibration()

                    # Reset smoothing targets to zero (calibrated neutral)
                    for name in right_arm_joints:
                        smoothed_targets[name] = 0.0

                    calibration_mode = False
                    print("[CALIBRATION] Done! Arm at side now maps to zero joint angles.")
                else:
                    # Map pose to joint targets (with calibration offset applied)
                    raw_targets = map_pose_to_joints(landmarks)

                    # Exponential smoothing
                    for name in right_arm_joints:
                        smoothed_targets[name] = alpha * raw_targets[name] + (1 - alpha) * smoothed_targets[name]

        except queue.Empty:
            pass  # No new pose data

        # PD control for each right arm joint
        for name in right_arm_joints:
            aid = actuator_ids[name]
            qpos_idx = qpos_indices[name]
            qvel_idx = qvel_indices[name]

            current_pos = data.qpos[qpos_idx]
            current_vel = data.qvel[qvel_idx]
            target_pos = smoothed_targets[name]

            # PD control
            torque = KP[name] * (target_pos - current_pos) - KD[name] * current_vel
            torque = clamp_torque(torque, name)
            data.ctrl[aid] = torque

        # Step simulation
        mujoco.mj_step(model, data)
        viewer.sync()

        # Print joint positions periodically
        current_time = time.time()
        if current_time - last_print > 0.1:
            print("\r", end="")
            for name in right_arm_joints:
                qpos_idx = qpos_indices[name]
                current = data.qpos[qpos_idx]
                target = smoothed_targets[name]
                error = target - current
                print(f"  {name:30s}: cur={current:7.3f} tgt={target:7.3f} err={error:6.3f}", end="")
            print("", end="", flush=True)
            last_print = current_time

        time.sleep(0.001)

print("\nDone!")
running = False
vision_t.join(timeout=1.0)