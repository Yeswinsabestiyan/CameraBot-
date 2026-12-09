"""
Live webcam pose tracking -> MuJoCo Unitree G1 BOTH arms control (Part 2).
- Fixed-base standing G1 with active stabilization on legs, waist
- Uses MediaPipe pose_world_landmarks for 3D joint mapping, pose_landmarks for display
- Neutral pose calibration saved to config/neutral_pose.json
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
    apply_calibration_and_limits,
    check_landmark_visibility,
    compute_calibration_offsets,
    compute_raw_arm_angles,
    compute_raw_left_arm_angles,
    ensure_pose_landmarker_model,
    get_landmark_3d,
    load_calibration,
    save_calibration,
)

CALIBRATION_TIMEOUT_SEC = 5.0
BASE_SMOOTHING_ALPHA = 0.30
RESUME_RAMP_FRAMES = 25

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
    # Right arm targets (matching replay_session.py expected names)
    "target_right_shoulder_pitch_rad", "target_right_shoulder_roll_rad",
    "target_right_shoulder_yaw_rad", "target_right_elbow_rad", "target_right_wrist_roll_rad",
    # Left arm targets (matching replay_session.py expected names)
    "target_left_shoulder_pitch_rad", "target_left_shoulder_roll_rad",
    "target_left_shoulder_yaw_rad", "target_left_elbow_rad", "target_left_wrist_roll_rad",
    # Tracking status per arm (matching replay_session.py expected names)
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
            print(f"\n[REC] Recording started: {self.file_path}")
            return self.file_path

    def log_frame(self, world_landmarks, raw_right, raw_left, targets_right, targets_left,
                  tracking_right_valid, tracking_left_valid):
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

            # Right arm targets (use NaN if None)
            if targets_right is not None:
                r_tgt_vals = [
                    f"{targets_right['right_shoulder_pitch_joint']:.6f}",
                    f"{targets_right['right_shoulder_roll_joint']:.6f}",
                    f"{targets_right['right_shoulder_yaw_joint']:.6f}",
                    f"{targets_right['right_elbow_joint']:.6f}",
                    f"{targets_right['right_wrist_roll_joint']:.6f}",
                ]
            else:
                r_tgt_vals = ["nan"] * 5

            # Left arm targets (use NaN if None)
            if targets_left is not None:
                l_tgt_vals = [
                    f"{targets_left['left_shoulder_pitch_joint']:.6f}",
                    f"{targets_left['left_shoulder_roll_joint']:.6f}",
                    f"{targets_left['left_shoulder_yaw_joint']:.6f}",
                    f"{targets_left['left_elbow_joint']:.6f}",
                    f"{targets_left['left_wrist_roll_joint']:.6f}",
                ]
            else:
                l_tgt_vals = ["nan"] * 5

            row = [
                f"{ts:.6f}",
                *r_lm_vals,
                *l_lm_vals,
                *r_tgt_vals,
                *l_tgt_vals,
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


def main(record_on_start=False):
    controller = G1RobotController()
    smoothed_targets = dict(DEFAULT_RIGHT_ARM_HANGING)
    controller.reset_to_standing_pose(right_arm_pose=smoothed_targets)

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
        print("\n[CALIBRATION] Hold your right arm naturally at your side. Waiting for a valid visible pose...")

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
                valid_right = (
                    image_landmarks is not None
                    and world_landmarks is not None
                    and check_landmark_visibility(image_landmarks, world_landmarks)
                )
                valid_left = valid_right  # same landmarks, check_landmark_visibility validates all 6 points

                if image_landmarks is not None:
                    drawing_utils.draw_landmarks(
                        display_frame,
                        image_landmarks,
                        connections=PoseLandmarksConnections.POSE_LANDMARKS,
                    )
                    h, w = display_frame.shape[:2]
                    # Draw right arm landmarks (green when tracking, red when lost)
                    for idx in (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST):
                        lm = image_landmarks[idx]
                        x, y = int(lm.x * w), int(lm.y * h)
                        color = (0, 255, 0) if valid_right else (0, 0, 255)
                        cv2.circle(display_frame, (x, y), 10, color, -1)
                    # Draw left arm landmarks (cyan when tracking, red when lost)
                    for idx in (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST):
                        lm = image_landmarks[idx]
                        x, y = int(lm.x * w), int(lm.y * h)
                        color = (255, 255, 0) if valid_left else (0, 0, 255)
                        cv2.circle(display_frame, (x, y), 10, color, -1)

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
    last_valid_right_time = 0.0
    last_valid_left_time = 0.0
    tracking_right_active = False
    tracking_left_active = False
    was_tracking_lost_right = True
    was_tracking_lost_left = True
    resume_counter_right = 0
    resume_counter_left = 0
    prev_pitch_right = None
    prev_pitch_left = None
    last_world_landmarks = None
    last_raw_right = None
    last_raw_left = None
    last_record_time = 0.0

    # Initial targets
    smoothed_right = dict(DEFAULT_RIGHT_ARM_HANGING)
    smoothed_left = dict(DEFAULT_LEFT_ARM_HANGING)
    controller.reset_to_standing_pose(right_arm_pose=smoothed_right, left_arm_pose=smoothed_left)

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

                    if calibration_requested:
                        # Calibration needs both arms visible
                        if valid_right and valid_left:
                            neutral_offsets = compute_calibration_offsets(world_landmarks)
                            if save_calibration(neutral_offsets):
                                print("[CALIBRATION] Success! Natural arms-at-side pose calibrated (both arms).")
                            else:
                                print("[CALIBRATION] Failed to write calibration file.")
                            smoothed_right = dict(DEFAULT_RIGHT_ARM_HANGING)
                            smoothed_left = dict(DEFAULT_LEFT_ARM_HANGING)
                            prev_pitch_right = 0.0
                            prev_pitch_left = 0.0
                            calibration_requested = False
                            with hud_lock:
                                hud_state["calibrating"] = False
                        # If only one arm visible during calibration, we wait for both

                    # Right arm processing
                    if valid_right:
                        last_valid_right_time = now
                        raw_right = compute_raw_arm_angles(world_landmarks, prev_pitch=prev_pitch_right)
                        prev_pitch_right = raw_right["right_shoulder_pitch_joint"]
                        last_raw_right = raw_right

                        target_right = apply_calibration_and_limits(
                            raw_right, controller.joint_ranges, neutral_offsets=neutral_offsets
                        )

                        if was_tracking_lost_right:
                            was_tracking_lost_right = False
                            resume_counter_right = 0
                            print("\n[TRACKING] Right arm resumed smoothly.")
                        tracking_right_active = True

                        # Smooth resume ramp
                        if resume_counter_right < RESUME_RAMP_FRAMES:
                            resume_counter_right += 1
                            eff_alpha_r = BASE_SMOOTHING_ALPHA * (resume_counter_right / RESUME_RAMP_FRAMES)
                        else:
                            eff_alpha_r = BASE_SMOOTHING_ALPHA

                        for name in RIGHT_ARM_JOINTS:
                            if name in ("right_shoulder_yaw_joint", "right_wrist_roll_joint"):
                                smoothed_right[name] = 0.0
                            else:
                                smoothed_right[name] = (
                                    eff_alpha_r * target_right[name]
                                    + (1.0 - eff_alpha_r) * smoothed_right[name]
                                )

                        with hud_lock:
                            hud_state["r_tracking_valid"] = True
                            hud_state["r_pitch_deg"] = np.degrees(smoothed_right["right_shoulder_pitch_joint"])
                            hud_state["r_roll_deg"] = np.degrees(smoothed_right["right_shoulder_roll_joint"])
                            hud_state["r_elbow_deg"] = np.degrees(smoothed_right["right_elbow_joint"])
                    else:
                        if tracking_right_active:
                            print("\n[TRACKING] Right arm TRACKING LOST - freezing at last valid target.")
                        tracking_right_active = False
                        was_tracking_lost_right = True
                        with hud_lock:
                            hud_state["r_tracking_valid"] = False

                    # Left arm processing
                    if valid_left:
                        last_valid_left_time = now
                        raw_left = compute_raw_left_arm_angles(world_landmarks, prev_pitch=prev_pitch_left)
                        prev_pitch_left = raw_left["left_shoulder_pitch_joint"]
                        last_raw_left = raw_left

                        target_left = apply_calibration_and_limits(
                            raw_left, controller.joint_ranges, neutral_offsets=neutral_offsets
                        )

                        if was_tracking_lost_left:
                            was_tracking_lost_left = False
                            resume_counter_left = 0
                            print("\n[TRACKING] Left arm resumed smoothly.")
                        tracking_left_active = True

                        # Smooth resume ramp
                        if resume_counter_left < RESUME_RAMP_FRAMES:
                            resume_counter_left += 1
                            eff_alpha_l = BASE_SMOOTHING_ALPHA * (resume_counter_left / RESUME_RAMP_FRAMES)
                        else:
                            eff_alpha_l = BASE_SMOOTHING_ALPHA

                        for name in LEFT_ARM_JOINTS:
                            if name in ("left_shoulder_yaw_joint", "left_wrist_roll_joint"):
                                smoothed_left[name] = 0.0
                            else:
                                smoothed_left[name] = (
                                    eff_alpha_l * target_left[name]
                                    + (1.0 - eff_alpha_l) * smoothed_left[name]
                                )

                        with hud_lock:
                            hud_state["l_tracking_valid"] = True
                            hud_state["l_pitch_deg"] = np.degrees(smoothed_left["left_shoulder_pitch_joint"])
                            hud_state["l_roll_deg"] = np.degrees(smoothed_left["left_shoulder_roll_joint"])
                            hud_state["l_elbow_deg"] = np.degrees(smoothed_left["left_elbow_joint"])
                    else:
                        if tracking_left_active:
                            print("\n[TRACKING] Left arm TRACKING LOST - freezing at last valid target.")
                        tracking_left_active = False
                        was_tracking_lost_left = True
                        with hud_lock:
                            hud_state["l_tracking_valid"] = False

            # Also treat stale vision stream (>0.5s without valid landmarks) as tracking lost
            if tracking_right_active and (now - last_valid_right_time > 0.5):
                tracking_right_active = False
                was_tracking_lost_right = True
                print("\n[TRACKING] Right arm TRACKING LOST (timeout) - freezing.")
                with hud_lock:
                    hud_state["r_tracking_valid"] = False

            if tracking_left_active and (now - last_valid_left_time > 0.5):
                tracking_left_active = False
                was_tracking_lost_left = True
                print("\n[TRACKING] Left arm TRACKING LOST (timeout) - freezing.")
                with hud_lock:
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
            controller.step(smoothed_right, smoothed_left)
            viewer.sync()

            # Log CSV at ~30 Hz when recording is enabled
            if recorder.is_recording and (now - last_record_time >= 1.0 / 30.0):
                recorder.log_frame(
                    last_world_landmarks, last_raw_right, last_raw_left,
                    smoothed_right, smoothed_left,
                    tracking_right_active, tracking_left_active
                )
                last_record_time = now

            if now - last_print > 0.1:
                r_tag = "TRACKING" if tracking_right_active else "LOST"
                l_tag = "TRACKING" if tracking_left_active else "LOST"
                print(
                    f"\r[R:{r_tag:8s} L:{l_tag:8s}] "
                    f"R: pitch={smoothed_right['right_shoulder_pitch_joint']:+.3f} roll={smoothed_right['right_shoulder_roll_joint']:+.3f} elbow={smoothed_right['right_elbow_joint']:+.3f} "
                    f"L: pitch={smoothed_left['left_shoulder_pitch_joint']:+.3f} roll={smoothed_left['left_shoulder_roll_joint']:+.3f} elbow={smoothed_left['left_elbow_joint']:+.3f}",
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
