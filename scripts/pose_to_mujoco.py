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
from mediapipe.tasks.python.vision import PoseLandmarksConnections, drawing_utils

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from g1_common import (  # noqa: E402
    DEFAULT_RIGHT_ARM_HANGING,
    DEFAULT_LEFT_ARM_HANGING,
    RECORDINGS_DIR,
    RIGHT_ARM_JOINTS,
    LEFT_ARM_JOINTS,
    RIGHT_GRIPPER_JOINTS,
    LEFT_GRIPPER_JOINTS,
    RIGHT_ELBOW,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    LEFT_ELBOW,
    LEFT_SHOULDER,
    LEFT_WRIST,
    G1RobotController,
    check_bilateral_landmark_visibility,
    compute_calibration_offsets,
    compute_raw_arm_angles,
    compute_raw_left_arm_angles,
    ensure_pose_landmarker_model,
    ensure_hand_landmarker_model,
    get_landmark_3d,
    load_calibration,
    load_hand_calibration,
    map_pose_to_joints,
    save_calibration,
    save_hand_calibration,
    calculate_hand_closedness,
    map_closedness_to_gripper,
    DEFAULT_HAND_CALIBRATION,
    GRIPPER_OPEN_POS,
    GRIPPER_CLOSED_POS,
)

CALIBRATION_TIMEOUT_SEC = 5.0
BASE_SMOOTHING_ALPHA = 0.30
RESUME_RAMP_FRAMES = 25
GRIPPER_SMOOTHING_ALPHA = 0.40  # Faster response for grippers (~0.2s)

# CSV_HEADER includes arm landmarks, raw angles, targets, tracking status,
# plus hand closedness and gripper targets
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
    # Hand detection status
    "right_hand_detected", "left_hand_detected",
    # Tracking status per arm
    "right_tracking_status", "left_tracking_status",
]


class SessionRecorder:
    """Thread-safe CSV session recorder storing landmarks, raw angles, targets, and status for both arms."""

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
            print(f"\n[REC] Recording started: {self.file_path}")
            return self.file_path

    def log_frame(self, world_landmarks, raw_right, raw_left, targets_right, targets_left,
                  tracking_right_valid, tracking_left_valid,
                  right_gripper_targets=None, left_gripper_targets=None,
                  right_closedness=None, left_closedness=None,
                  right_hand_detected=False, left_hand_detected=False):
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

            row = [
                f"{ts:.6f}",
                *r_lm_vals,
                *l_lm_vals,
                *r_tgt_vals,
                *l_tgt_vals,
                *r_grip_vals,
                *l_grip_vals,
                r_closed_val, l_closed_val,
                r_hand_det, l_hand_det,
                r_status, l_status,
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
    """Independent per-hand closedness tracking with smoothing and hold-on-loss."""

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
                    print(f"\n[HAND] {self.label} hand tracking resumed.")

                self.tracking_active = True

                # EMA smoothing for closedness
                self.smoothed_closedness = (
                    GRIPPER_SMOOTHING_ALPHA * closedness
                    + (1.0 - GRIPPER_SMOOTHING_ALPHA) * self.smoothed_closedness
                )

                # Map to gripper position
                target_pos = map_closedness_to_gripper(
                    self.smoothed_closedness, self.open_cal, self.fist_cal
                )
                self.smoothed_gripper_pos = (
                    GRIPPER_SMOOTHING_ALPHA * target_pos
                    + (1.0 - GRIPPER_SMOOTHING_ALPHA) * self.smoothed_gripper_pos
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


class ArmTracker:
    """Independent per-arm tracking state, freeze-on-loss, smooth resume ramp, and EMA smoothing."""

    def __init__(self, label, arm_joints, default_hanging):
        self.label = label
        self.arm_joints = list(arm_joints)
        self.default_hanging = dict(default_hanging)
        self.pitch_joint = f"{label.lower()}_shoulder_pitch_joint"
        self.unobservable = (
            f"{label.lower()}_shoulder_yaw_joint",
            f"{label.lower()}_wrist_roll_joint",
        )
        self.smoothed = dict(default_hanging)
        self.prev_pitch = None
        self.last_raw = None
        self.last_valid_time = 0.0
        self.tracking_active = False
        self.was_tracking_lost = True
        self.resume_counter = 0

    def update(self, valid, mapped_targets, raw_angles, now):
        if valid and mapped_targets is not None and raw_angles is not None:
            self.last_valid_time = now
            self.prev_pitch = raw_angles[self.pitch_joint]
            self.last_raw = raw_angles

            if self.was_tracking_lost:
                self.was_tracking_lost = False
                self.resume_counter = 0
                print(f"\n[TRACKING] {self.label} arm resumed smoothly.")
            self.tracking_active = True

            if self.resume_counter < RESUME_RAMP_FRAMES:
                self.resume_counter += 1
                eff_alpha = BASE_SMOOTHING_ALPHA * (self.resume_counter / RESUME_RAMP_FRAMES)
            else:
                eff_alpha = BASE_SMOOTHING_ALPHA

            for name in self.arm_joints:
                if name in self.unobservable:
                    self.smoothed[name] = 0.0
                else:
                    self.smoothed[name] = (
                        eff_alpha * mapped_targets[name]
                        + (1.0 - eff_alpha) * self.smoothed[name]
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


class BilateralPoseTracker:
    """Coordinates independent right- and left-arm pose tracking via map_pose_to_joints()."""

    def __init__(self, joint_ranges):
        self.joint_ranges = joint_ranges
        self.right = ArmTracker("Right", RIGHT_ARM_JOINTS, DEFAULT_RIGHT_ARM_HANGING)
        self.left = ArmTracker("Left", LEFT_ARM_JOINTS, DEFAULT_LEFT_ARM_HANGING)

    def process_frame(self, world_landmarks, valid_right, valid_left, now, neutral_offsets=None):
        has_right = bool(valid_right and world_landmarks is not None)
        has_left = bool(valid_left and world_landmarks is not None)

        mapped = None
        raw_right = None
        raw_left = None
        if has_right or has_left:
            mapped = map_pose_to_joints(
                world_landmarks,
                self.joint_ranges,
                neutral_offsets=neutral_offsets,
                prev_pitch=self.right.prev_pitch,
                prev_left_pitch=self.left.prev_pitch,
            )
            if has_right:
                raw_right = compute_raw_arm_angles(world_landmarks, prev_pitch=self.right.prev_pitch)
            if has_left:
                raw_left = compute_raw_left_arm_angles(world_landmarks, prev_pitch=self.left.prev_pitch)

        self.right.update(has_right, mapped, raw_right, now)
        self.left.update(has_left, mapped, raw_left, now)

    def check_timeouts(self, now, timeout_sec=0.5):
        r_timed_out = self.right.check_timeout(now, timeout_sec=timeout_sec)
        l_timed_out = self.left.check_timeout(now, timeout_sec=timeout_sec)
        return r_timed_out, l_timed_out

    def reset_for_calibration(self):
        self.right.reset()
        self.left.reset()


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


def main(record_on_start=False):
    controller = G1RobotController()
    tracker = BilateralPoseTracker(controller.joint_ranges)
    controller.reset_to_standing_pose(
        right_arm_pose=tracker.right.smoothed,
        left_arm_pose=tracker.left.smoothed,
    )

    neutral_offsets = load_calibration()
    recorder = SessionRecorder()
    if record_on_start:
        recorder.start()

    pose_queue = queue.Queue(maxsize=2)
    running = True
    calibration_requested = False
    calibration_deadline = 0.0

    # Shared status for webcam HUD overlay (bilateral keys)
    hud_state = {
        "calibrating": False,
        "recording": recorder.is_recording,
        "r_pitch_deg": 0.0,
        "r_roll_deg": 0.0,
        "r_elbow_deg": 0.0,
        "l_pitch_deg": 0.0,
        "l_roll_deg": 0.0,
        "l_elbow_deg": 0.0,
        "r_tracking_valid": False,
        "l_tracking_valid": False,
    }
    hud_lock = threading.Lock()

    def start_calibration():
        nonlocal calibration_requested, calibration_deadline
        calibration_requested = True
        calibration_deadline = time.perf_counter() + CALIBRATION_TIMEOUT_SEC
        with hud_lock:
            hud_state["calibrating"] = True
        print("\n[CALIBRATION] Hold BOTH arms naturally at your sides. Waiting for a valid visible pose...")

    def toggle_recording():
        if recorder.is_recording:
            recorder.stop()
        else:
            recorder.start()
        with hud_lock:
            hud_state["recording"] = recorder.is_recording

    def vision_thread():
        nonlocal running
        cap = None
        detector = None
        try:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                print("Error: Could not open webcam")
                running = False
                return

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)

            mp_model_path = ensure_pose_landmarker_model()
            base_options = mp_python.BaseOptions(model_asset_path=mp_model_path)
            options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                output_segmentation_masks=False,
            )

            detector = vision.PoseLandmarker.create_from_options(options)
            start_t = time.perf_counter()
            prev_t = start_t
            last_ts_ms = -1
            fps = 0.0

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

                detection_result = detector.detect_for_video(mp_image, ts_ms)
                display_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)

                image_landmarks = detection_result.pose_landmarks[0] if detection_result.pose_landmarks else None
                world_landmarks = (
                    detection_result.pose_world_landmarks[0]
                    if detection_result.pose_world_landmarks
                    else None
                )

                # Check visibility for both arms independently
                if image_landmarks is not None and world_landmarks is not None:
                    valid_right, valid_left = check_bilateral_landmark_visibility(
                        image_landmarks, world_landmarks
                    )
                else:
                    valid_right, valid_left = False, False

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

                # Deliver latest frame status to control loop (drop stale item if full)
                payload = (world_landmarks if (valid_right or valid_left) else None, valid_right, valid_left)
                if pose_queue.full():
                    try:
                        pose_queue.get_nowait()
                    except queue.Empty:
                        pass
                try:
                    pose_queue.put_nowait(payload)
                except queue.Full:
                    pass

                # Lightweight FPS computation
                now_t = time.perf_counter()
                dt = now_t - prev_t
                prev_t = now_t
                if dt > 0:
                    inst_fps = 1.0 / dt
                    fps = inst_fps if fps == 0.0 else (0.9 * fps + 0.1 * inst_fps)

                with hud_lock:
                    is_cal = hud_state["calibrating"]
                    is_rec = hud_state["recording"]
                    r_pitch = hud_state["r_pitch_deg"]
                    r_roll = hud_state["r_roll_deg"]
                    r_elbow = hud_state["r_elbow_deg"]
                    l_pitch = hud_state["l_pitch_deg"]
                    l_roll = hud_state["l_roll_deg"]
                    l_elbow = hud_state["l_elbow_deg"]
                    r_tracking = hud_state["r_tracking_valid"]
                    l_tracking = hud_state["l_tracking_valid"]

                # Right arm HUD
                if r_tracking:
                    cv2.putText(
                        display_frame,
                        f"R Pitch: {r_pitch:+.1f} deg | Roll: {r_roll:+.1f} deg | Elbow: {r_elbow:+.1f} deg",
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
                        f"L Pitch: {l_pitch:+.1f} deg | Roll: {l_roll:+.1f} deg | Elbow: {l_elbow:+.1f} deg",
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

                if is_cal:
                    cv2.putText(
                        display_frame,
                        "CALIBRATING: Hold BOTH arms naturally at sides...",
                        (10, 85),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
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

                cv2.putText(
                    display_frame,
                    f"FPS: {fps:.1f}",
                    (10, display_frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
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
        except Exception as exc:
            print(f"\nError in webcam/MediaPipe vision pipeline: {exc}")
            running = False
        finally:
            if cap is not None:
                cap.release()
            cv2.destroyAllWindows()
            if detector is not None:
                detector.close()

    def key_callback(key):
        nonlocal running
        if key == 256:  # ESC
            running = False
            print("\nExiting...")
        elif key == 67:  # C
            start_calibration()
        elif key == 82:  # R
            toggle_recording()

    print("\n=== POSE-TO-MUJOCO CONTROL STARTED (PART 2 - BILATERAL) ===")
    print("Controls:")
    print("  - Move BOTH arms in front of the webcam")
    print("  - Press 'C' (in MuJoCo viewer or webcam window) to calibrate neutral pose for both arms")
    print("  - Press 'R' (in MuJoCo viewer or webcam window) to start/stop CSV recording")
    print("  - Press 'q' in webcam window or ESC in MuJoCo viewer to exit\n")

    vision_t = threading.Thread(target=vision_thread, daemon=True)
    vision_t.start()

    # Bilateral tracking state
    last_print = 0.0
    last_world_landmarks = None
    last_record_time = 0.0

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
                world_landmarks, valid_right, valid_left = latest_payload
                if world_landmarks is not None:
                    last_world_landmarks = world_landmarks

                if calibration_requested and world_landmarks is not None and valid_right and valid_left:
                    neutral_offsets = compute_calibration_offsets(world_landmarks)
                    if save_calibration(neutral_offsets):
                        print("[CALIBRATION] Success! Natural arms-at-side pose calibrated (both arms).")
                    else:
                        print("[CALIBRATION] Failed to write calibration file.")
                    tracker.reset_for_calibration()
                    calibration_requested = False
                    with hud_lock:
                        hud_state["calibrating"] = False
                else:
                    tracker.process_frame(
                        world_landmarks,
                        valid_right,
                        valid_left,
                        now,
                        neutral_offsets=neutral_offsets,
                    )

                with hud_lock:
                    hud_state["r_tracking_valid"] = tracker.right.tracking_active
                    hud_state["l_tracking_valid"] = tracker.left.tracking_active
                    if tracker.right.tracking_active:
                        hud_state["r_pitch_deg"] = np.degrees(tracker.right.smoothed["right_shoulder_pitch_joint"])
                        hud_state["r_roll_deg"] = np.degrees(tracker.right.smoothed["right_shoulder_roll_joint"])
                        hud_state["r_elbow_deg"] = np.degrees(tracker.right.smoothed["right_elbow_joint"])
                    if tracker.left.tracking_active:
                        hud_state["l_pitch_deg"] = np.degrees(tracker.left.smoothed["left_shoulder_pitch_joint"])
                        hud_state["l_roll_deg"] = np.degrees(tracker.left.smoothed["left_shoulder_roll_joint"])
                        hud_state["l_elbow_deg"] = np.degrees(tracker.left.smoothed["left_elbow_joint"])

            # Also treat stale vision stream (>0.5s without valid landmarks) as tracking lost per arm
            r_timed_out, l_timed_out = tracker.check_timeouts(now, timeout_sec=0.5)
            if r_timed_out or l_timed_out:
                with hud_lock:
                    if r_timed_out:
                        hud_state["r_tracking_valid"] = False
                    if l_timed_out:
                        hud_state["l_tracking_valid"] = False

            # Handle calibration timeout if no valid pose arrived
            if calibration_requested and now > calibration_deadline:
                calibration_requested = False
                with hud_lock:
                    hud_state["calibrating"] = False
                print(
                    f"\n[CALIBRATION] Failed: both arms were not clearly visible within "
                    f"{CALIBRATION_TIMEOUT_SEC:.1f}s. Keeping previous calibration."
                )

            # Step physics (controls both arms + stabilizes legs, waist)
            controller.step(tracker.right.smoothed, tracker.left.smoothed)
            viewer.sync()

            # Log CSV at ~30 Hz when recording is enabled
            if recorder.is_recording and (now - last_record_time >= 1.0 / 30.0):
                recorder.log_frame(
                    last_world_landmarks,
                    tracker.right.last_raw,
                    tracker.left.last_raw,
                    tracker.right.smoothed,
                    tracker.left.smoothed,
                    tracker.right.tracking_active,
                    tracker.left.tracking_active,
                )
                last_record_time = now

            if now - last_print > 0.1:
                r_tag = "TRACKING" if tracker.right.tracking_active else "LOST"
                l_tag = "TRACKING" if tracker.left.tracking_active else "LOST"
                print(
                    f"\r[R:{r_tag:8s} L:{l_tag:8s}] "
                    f"R: pitch={tracker.right.smoothed['right_shoulder_pitch_joint']:+.3f} roll={tracker.right.smoothed['right_shoulder_roll_joint']:+.3f} elbow={tracker.right.smoothed['right_elbow_joint']:+.3f} "
                    f"L: pitch={tracker.left.smoothed['left_shoulder_pitch_joint']:+.3f} roll={tracker.left.smoothed['left_shoulder_roll_joint']:+.3f} elbow={tracker.left.smoothed['left_elbow_joint']:+.3f}",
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
    parser = argparse.ArgumentParser(description="CameraBot Part 1: Webcam pose tracking -> MuJoCo G1")
    parser.add_argument("--record", action="store_true", help="Start CSV session recording immediately")
    args = parser.parse_args()
    main(record_on_start=args.record)
