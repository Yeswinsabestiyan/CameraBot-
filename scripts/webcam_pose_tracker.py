"""
Step 4: Webcam tracking with OpenCV + MediaPipe Pose (MediaPipe 1.x Tasks API)
Detects human pose landmarks from webcam feed.
"""
import cv2
import mediapipe as mp
import numpy as np
import time
import os
import urllib.request

# MediaPipe 1.x Tasks API
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision import PoseLandmarksConnections

# Key landmarks for right arm (MediaPipe Pose indices)
RIGHT_SHOULDER = 11
RIGHT_ELBOW = 13
RIGHT_WRIST = 15
LEFT_SHOULDER = 12
LEFT_ELBOW = 14
LEFT_WRIST = 16

def calculate_angle(a, b, c):
    """Calculate angle between three points (b is the vertex)."""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    angle = np.arccos(cosine_angle)
    return angle

def get_landmark_3d(landmarks, idx):
    """Get 3D landmark coordinates (normalized)."""
    lm = landmarks[idx]
    return np.array([lm.x, lm.y, lm.z])

def download_model():
    """Download MediaPipe pose landmarker model if not present."""
    model_path = 'pose_landmarker_lite.task'
    if not os.path.exists(model_path):
        print(f"Downloading MediaPipe model: {model_path}")
        url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
        urllib.request.urlretrieve(url, model_path)
        print("Model downloaded.")
    return model_path

def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    # Set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # Initialize MediaPipe PoseLandmarker (MediaPipe 1.x Tasks API)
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

    print("Webcam pose tracking started. Press 'q' to quit.")
    print("Right arm landmarks: shoulder(11), elbow(13), wrist(15)")

    prev_time = 0
    frame_timestamp_ms = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Flip horizontally for mirror view
        frame = cv2.flip(frame, 1)

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Process pose (VIDEO mode requires timestamp)
        frame_timestamp_ms += 33  # ~30 FPS
        detection_result = detector.detect_for_video(mp_image, frame_timestamp_ms)

        # Convert back to BGR for display
        frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)

        # Draw landmarks
        if detection_result.pose_landmarks:
            landmarks = detection_result.pose_landmarks[0]  # First detected pose

            # Draw pose connections
            drawing_utils.draw_landmarks(
                frame,
                landmarks,
                connections=PoseLandmarksConnections.POSE_LANDMARKS
            )

            # Check visibility of right arm landmarks
            right_shoulder_vis = landmarks[RIGHT_SHOULDER].visibility
            right_elbow_vis = landmarks[RIGHT_ELBOW].visibility
            right_wrist_vis = landmarks[RIGHT_WRIST].visibility

            if right_shoulder_vis > 0.5 and right_elbow_vis > 0.5 and right_wrist_vis > 0.5:
                # Get 3D coordinates
                shoulder_3d = get_landmark_3d(landmarks, RIGHT_SHOULDER)
                elbow_3d = get_landmark_3d(landmarks, RIGHT_ELBOW)
                wrist_3d = get_landmark_3d(landmarks, RIGHT_WRIST)

                # Calculate elbow angle (shoulder-elbow-wrist)
                elbow_angle = calculate_angle(shoulder_3d, elbow_3d, wrist_3d)
                elbow_angle_deg = np.degrees(elbow_angle)

                # Calculate shoulder angles
                # Shoulder pitch: angle between shoulder-elbow vector and vertical (y-axis)
                shoulder_to_elbow = elbow_3d - shoulder_3d
                shoulder_pitch = np.arctan2(shoulder_to_elbow[1], -shoulder_to_elbow[2])
                shoulder_pitch_deg = np.degrees(shoulder_pitch)

                # Shoulder roll: angle in horizontal plane (x-z)
                shoulder_roll = np.arctan2(shoulder_to_elbow[0], -shoulder_to_elbow[2])
                shoulder_roll_deg = np.degrees(shoulder_roll)

                # Display angles on frame
                cv2.putText(frame, f"Elbow: {elbow_angle_deg:.1f} deg", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"Shoulder Pitch: {shoulder_pitch_deg:.1f} deg", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"Shoulder Roll: {shoulder_roll_deg:.1f} deg", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # Draw right arm landmarks with larger circles
                h, w = frame.shape[:2]
                for idx in [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST]:
                    lm = landmarks[idx]
                    x, y = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (x, y), 10, (0, 0, 255), -1)
                    cv2.putText(frame, str(idx), (x + 15, y),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            else:
                cv2.putText(frame, "Right arm not fully visible", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Calculate FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time > 0 else 0
        prev_time = curr_time

        # Display FPS
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, frame.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow('MediaPipe Pose - Right Arm Tracking', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.close()

if __name__ == "__main__":
    main()