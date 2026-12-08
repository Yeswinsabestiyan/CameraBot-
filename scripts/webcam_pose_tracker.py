"""
Standalone webcam pose tracker using OpenCV + MediaPipe Pose (Tasks API).
Uses pose_landmarks for display drawing/visibility and pose_world_landmarks
for 3D G1 joint angle estimation.
"""
import os
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import PoseLandmarksConnections, drawing_utils

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from g1_common import (  # noqa: E402
    RIGHT_ELBOW,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    check_landmark_visibility,
    compute_raw_arm_angles,
    ensure_pose_landmarker_model,
)


def main():
    cap = None
    detector = None
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)

        model_path = ensure_pose_landmarker_model()
        base_options = mp_python.BaseOptions(model_asset_path=model_path)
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

        print("Webcam pose tracking started. Press 'q' to quit.")
        print("Mirrored right arm landmarks: shoulder(11), elbow(13), wrist(15)")

        prev_time = time.perf_counter()
        fps = 0.0
        prev_pitch = None
        start_time = time.perf_counter()
        last_ts_ms = -1

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms = int((time.perf_counter() - start_time) * 1000.0)
            if timestamp_ms <= last_ts_ms:
                timestamp_ms = last_ts_ms + 1
            last_ts_ms = timestamp_ms
            detection_result = detector.detect_for_video(mp_image, timestamp_ms)

            display_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
            tracking_valid = False

            if detection_result.pose_landmarks:
                image_landmarks = detection_result.pose_landmarks[0]
                world_landmarks = (
                    detection_result.pose_world_landmarks[0]
                    if detection_result.pose_world_landmarks
                    else None
                )

                drawing_utils.draw_landmarks(
                    display_frame,
                    image_landmarks,
                    connections=PoseLandmarksConnections.POSE_LANDMARKS,
                )

                if world_landmarks is not None and check_landmark_visibility(image_landmarks, world_landmarks):
                    tracking_valid = True
                    raw_angles = compute_raw_arm_angles(world_landmarks, prev_pitch=prev_pitch)
                    prev_pitch = raw_angles["right_shoulder_pitch_joint"]

                    pitch_deg = np.degrees(raw_angles["right_shoulder_pitch_joint"])
                    roll_deg = np.degrees(raw_angles["right_shoulder_roll_joint"])
                    elbow_deg = np.degrees(raw_angles["right_elbow_joint"])

                    cv2.putText(
                        display_frame,
                        f"Shoulder Pitch: {pitch_deg:+.1f} deg",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )
                    cv2.putText(
                        display_frame,
                        f"Shoulder Roll:  {roll_deg:+.1f} deg",
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )
                    cv2.putText(
                        display_frame,
                        f"Elbow Target:   {elbow_deg:+.1f} deg",
                        (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )

                    h, w = display_frame.shape[:2]
                    for idx in (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST):
                        lm = image_landmarks[idx]
                        x, y = int(lm.x * w), int(lm.y * h)
                        cv2.circle(display_frame, (x, y), 10, (0, 0, 255), -1)
                        cv2.putText(
                            display_frame,
                            str(idx),
                            (x + 15, y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 0, 255),
                            2,
                        )

            if not tracking_valid:
                cv2.putText(
                    display_frame,
                    "TRACKING LOST - Show right arm",
                    (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

            curr_time = time.perf_counter()
            dt = curr_time - prev_time
            prev_time = curr_time
            if dt > 0:
                inst_fps = 1.0 / dt
                fps = inst_fps if fps == 0.0 else (0.9 * fps + 0.1 * inst_fps)

            cv2.putText(
                display_frame,
                f"FPS: {fps:.1f}",
                (10, display_frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.imshow("MediaPipe Pose - Right Arm Tracking", display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except Exception as exc:
        print(f"Error in webcam pose tracker: {exc}")
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        if detector is not None:
            detector.close()


if __name__ == "__main__":
    main()
