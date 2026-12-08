"""
Live webcam pose tracking -> MuJoCo Unitree G1 right-arm control (Part 1).
- Fixed-base standing G1 with active stabilization on legs, waist, and left arm
- Uses MediaPipe pose_world_landmarks for 3D joint mapping, pose_landmarks for display
- Neutral pose calibration saved to config/neutral_pose.json
- FPS overlay, TRACKING LOST freeze + smooth resume, and CSV session recording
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
    RECORDINGS_DIR,
    RIGHT_ARM_JOINTS,
    RIGHT_ELBOW,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    G1RobotController,
    apply_calibration_and_limits,
    check_landmark_visibility,
    compute_calibration_offsets,
    compute_raw_arm_angles,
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
    "shoulder_x",
    "shoulder_y",
    "shoulder_z",
    "elbow_x",
    "elbow_y",
    "elbow_z",
    "wrist_x",
    "wrist_y",
    "wrist_z",
    "raw_shoulder_pitch_rad",
    "raw_shoulder_roll_rad",
    "raw_elbow_rad",
    "target_shoulder_pitch_rad",
    "target_shoulder_roll_rad",
    "target_shoulder_yaw_rad",
    "target_elbow_rad",
    "target_wrist_roll_rad",
    "tracking_status",
]


class SessionRecorder:
    """Thread-safe CSV session recorder storing landmarks, raw angles, targets, and status."""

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

    def log_frame(self, world_landmarks, raw_angles, targets, tracking_valid):
        with self._lock:
            if self.writer is None:
                return
            ts = time.perf_counter() - self.start_time
            if tracking_valid and world_landmarks is not None and raw_angles is not None:
                s = get_landmark_3d(world_landmarks, RIGHT_SHOULDER)
                e = get_landmark_3d(world_landmarks, RIGHT_ELBOW)
                w = get_landmark_3d(world_landmarks, RIGHT_WRIST)
                lm_vals = [
                    f"{s[0]:.6f}", f"{s[1]:.6f}", f"{s[2]:.6f}",
                    f"{e[0]:.6f}", f"{e[1]:.6f}", f"{e[2]:.6f}",
                    f"{w[0]:.6f}", f"{w[1]:.6f}", f"{w[2]:.6f}",
                    f"{raw_angles['right_shoulder_pitch_joint']:.6f}",
                    f"{raw_angles['right_shoulder_roll_joint']:.6f}",
                    f"{raw_angles['right_elbow_joint']:.6f}",
                ]
                status = "TRACKING"
            else:
                lm_vals = ["nan"] * 12
                status = "TRACKING_LOST"

            row = [
                f"{ts:.6f}",
                *lm_vals,
                f"{targets['right_shoulder_pitch_joint']:.6f}",
                f"{targets['right_shoulder_roll_joint']:.6f}",
                f"{targets['right_shoulder_yaw_joint']:.6f}",
                f"{targets['right_elbow_joint']:.6f}",
                f"{targets['right_wrist_roll_joint']:.6f}",
                status,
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

    # Shared status for webcam HUD overlay
    hud_state = {
        "tracking_valid": False,
        "calibrating": False,
        "recording": recorder.is_recording,
        "pitch_deg": 0.0,
        "roll_deg": 0.0,
        "elbow_deg": np.degrees(smoothed_targets["right_elbow_joint"]),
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

                valid_pose = (
                    image_landmarks is not None
                    and world_landmarks is not None
                    and check_landmark_visibility(image_landmarks, world_landmarks)
                )

                if image_landmarks is not None:
                    drawing_utils.draw_landmarks(
                        display_frame,
                        image_landmarks,
                        connections=PoseLandmarksConnections.POSE_LANDMARKS,
                    )
                    h, w = display_frame.shape[:2]
                    for idx in (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST):
                        lm = image_landmarks[idx]
                        x, y = int(lm.x * w), int(lm.y * h)
                        color = (0, 255, 0) if valid_pose else (0, 0, 255)
                        cv2.circle(display_frame, (x, y), 10, color, -1)

                # Deliver latest frame status to control loop (drop stale item if full)
                payload = (world_landmarks if valid_pose else None, valid_pose)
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
                    p_deg = hud_state["pitch_deg"]
                    r_deg = hud_state["roll_deg"]
                    e_deg = hud_state["elbow_deg"]

                if valid_pose:
                    cv2.putText(
                        display_frame,
                        f"Pitch: {p_deg:+.1f} deg | Roll: {r_deg:+.1f} deg | Elbow: {e_deg:+.1f} deg",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2,
                    )
                else:
                    cv2.putText(
                        display_frame,
                        "TRACKING LOST - Arm frozen (show right arm)",
                        (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )

                if is_cal:
                    cv2.putText(
                        display_frame,
                        "CALIBRATING: Hold right arm naturally at your side...",
                        (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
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

                cv2.imshow("MediaPipe Pose - CameraBot Part 1", display_frame)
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

    print("\n=== POSE-TO-MUJOCO CONTROL STARTED (PART 1) ===")
    print("Controls:")
    print("  - Move your right arm in front of the webcam")
    print("  - Press 'C' (in MuJoCo viewer or webcam window) to calibrate neutral pose")
    print("  - Press 'R' (in MuJoCo viewer or webcam window) to start/stop CSV recording")
    print("  - Press 'q' in webcam window or ESC in MuJoCo viewer to exit\n")

    vision_t = threading.Thread(target=vision_thread, daemon=True)
    vision_t.start()

    last_print = 0.0
    last_valid_time = 0.0
    tracking_active = False
    was_tracking_lost = True
    resume_counter = 0
    prev_pitch = None
    last_world_landmarks = None
    last_raw_angles = None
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
                world_landmarks, valid_pose = latest_payload
                if valid_pose and world_landmarks is not None:
                    last_valid_time = now
                    last_world_landmarks = world_landmarks

                    if calibration_requested:
                        neutral_offsets = compute_calibration_offsets(world_landmarks)
                        if save_calibration(neutral_offsets):
                            print("[CALIBRATION] Success! Natural arm-at-side pose calibrated.")
                        else:
                            print("[CALIBRATION] Failed to write calibration file.")
                        smoothed_targets = dict(DEFAULT_RIGHT_ARM_HANGING)
                        prev_pitch = 0.0
                        calibration_requested = False
                        with hud_lock:
                            hud_state["calibrating"] = False
                    else:
                        raw_angles = compute_raw_arm_angles(world_landmarks, prev_pitch=prev_pitch)
                        prev_pitch = raw_angles["right_shoulder_pitch_joint"]
                        last_raw_angles = raw_angles

                        target_angles = apply_calibration_and_limits(
                            raw_angles, controller.joint_ranges, neutral_offsets=neutral_offsets
                        )

                        if was_tracking_lost:
                            was_tracking_lost = False
                            resume_counter = 0
                            print("\n[TRACKING] Resumed smoothly.")
                        tracking_active = True

                        # Smooth resume ramp prevents jumps if arm moved while out of view
                        if resume_counter < RESUME_RAMP_FRAMES:
                            resume_counter += 1
                            eff_alpha = BASE_SMOOTHING_ALPHA * (resume_counter / RESUME_RAMP_FRAMES)
                        else:
                            eff_alpha = BASE_SMOOTHING_ALPHA

                        for name in RIGHT_ARM_JOINTS:
                            if name in ("right_shoulder_yaw_joint", "right_wrist_roll_joint"):
                                smoothed_targets[name] = 0.0
                            else:
                                smoothed_targets[name] = (
                                    eff_alpha * target_angles[name]
                                    + (1.0 - eff_alpha) * smoothed_targets[name]
                                )

                        with hud_lock:
                            hud_state["tracking_valid"] = True
                            hud_state["pitch_deg"] = np.degrees(smoothed_targets["right_shoulder_pitch_joint"])
                            hud_state["roll_deg"] = np.degrees(smoothed_targets["right_shoulder_roll_joint"])
                            hud_state["elbow_deg"] = np.degrees(smoothed_targets["right_elbow_joint"])
                else:
                    # Explicit invalid frame -> freeze targets at last valid values
                    if tracking_active:
                        print("\n[TRACKING] TRACKING LOST - freezing right arm at last valid target.")
                    tracking_active = False
                    was_tracking_lost = True
                    with hud_lock:
                        hud_state["tracking_valid"] = False

            # Also treat stale vision stream (>0.5s without valid landmarks) as tracking lost
            if tracking_active and (now - last_valid_time > 0.5):
                tracking_active = False
                was_tracking_lost = True
                print("\n[TRACKING] TRACKING LOST (timeout) - freezing right arm.")
                with hud_lock:
                    hud_state["tracking_valid"] = False

            # Handle calibration timeout if no valid pose arrived
            if calibration_requested and now > calibration_deadline:
                calibration_requested = False
                with hud_lock:
                    hud_state["calibrating"] = False
                print(
                    f"\n[CALIBRATION] Failed: right arm was not clearly visible within "
                    f"{CALIBRATION_TIMEOUT_SEC:.1f}s. Keeping previous calibration."
                )

            # Step physics (controls right arm + stabilizes legs, waist, left arm)
            controller.step(smoothed_targets)
            viewer.sync()

            # Log CSV at ~30 Hz when recording is enabled
            if recorder.is_recording and (now - last_record_time >= 1.0 / 30.0):
                recorder.log_frame(last_world_landmarks, last_raw_angles, smoothed_targets, tracking_active)
                last_record_time = now

            if now - last_print > 0.1:
                status_tag = "TRACKING" if tracking_active else "LOST"
                print(
                    f"\r[{status_tag:8s}] "
                    f"pitch={smoothed_targets['right_shoulder_pitch_joint']:+.3f} "
                    f"roll={smoothed_targets['right_shoulder_roll_joint']:+.3f} "
                    f"elbow={smoothed_targets['right_elbow_joint']:+.3f} "
                    f"yaw={smoothed_targets['right_shoulder_yaw_joint']:+.3f} "
                    f"wrist={smoothed_targets['right_wrist_roll_joint']:+.3f}",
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
