# CameraBot

Real-time webcam-to-MuJoCo teleoperation for the Unitree G1 humanoid right arm using OpenCV, MediaPipe Pose, and MuJoCo 4.1.0 on Windows.

---

## 1. Project Overview

CameraBot tracks your right arm with a standard laptop/USB webcam and mirrors your shoulder and elbow motion onto a simulated Unitree G1 23-DOF humanoid robot in MuJoCo. Part 1 focuses on upright robot stability, accurate 3D pose-to-joint angle mapping, neutral-pose calibration, tracking-loss safety, and session recording/replay.

## 2. Project Objective

- **Part 1 (Completed):** Real-time right-arm imitation in MuJoCo (`pose_to_mujoco.py`) with keyboard testing (`keyboard_control_right_arm.py`), neutral-pose calibration, FPS & tracking-lost handling, and CSV session recording/replay.
- **Part 2 (Planned):** Cup pick-and-place task with fist detection and self-collision / speed safety limits.
- **Part 3 (Planned):** Virtual IMU + camera sensor fusion and error comparison against ground-truth trajectories.

## 3. Technologies Used

- **Physics Simulation:** MuJoCo `4.1.0` (`mujoco`, `mujoco.viewer`)
- **Robot Model:** Unitree G1 23-DOF fixed-base MJCF (`assets/g1_23dof.xml`)
- **Pose Estimation:** MediaPipe Pose Landmarker `1.3.0+` (`pose_landmarker_lite.task`, `pose_world_landmarks` for 3D geometry)
- **Video & HUD:** OpenCV (`opencv-python`)
- **Math:** NumPy (`numpy`)

## 4. Repository Structure

```text
P4_camerabot/
├── assets/
│   ├── g1_23dof.xml                  # Fixed-base Unitree G1 23-DOF MJCF model
│   └── meshes/                       # G1 STL mesh assets
├── config/
│   └── neutral_pose.json             # Saved neutral calibration offsets (auto-created)
├── recordings/                       # Saved CSV tracking sessions (auto-created, gitignored)
├── scripts/
│   ├── g1_common.py                  # Shared paths, G1 controller, 3D angle mapping, calibration I/O
│   ├── pose_to_mujoco.py             # Live webcam tracking -> MuJoCo G1 control + CSV recording
│   ├── keyboard_control_right_arm.py # Manual keyboard control for all 5 right-arm joints
│   ├── replay_session.py             # Replay recorded CSV sessions in MuJoCo
│   ├── webcam_pose_tracker.py        # Standalone webcam pose + angle preview
│   ├── test_pose_mapping.py          # Automated validation suite (model, physics, angles, calibration, replay)
│   ├── verify_model_viewer.py        # Mesh, actuator, joint limit & stability check
│   ├── test_g1_load.py               # Quick MJCF inspection script
│   ├── pose_landmarker_lite.task     # MediaPipe Pose Landmarker model
│   └── ...                           # Diagnostic utility scripts
├── unitree_ros/                      # Upstream Unitree ROS description submodule (reference)
├── G1_Arm_Simulation_3_Parts.docx    # 3-part project plan document
├── requirements.txt                  # Python dependencies
├── test_mujoco.py                    # Minimal MuJoCo sanity check
└── README.md
```

## 5. Installation Instructions for Windows

1. Install **Python 3.12** (64-bit) from https://www.python.org/downloads/windows/ and ensure **Add Python to PATH** is checked.
2. Install **Git for Windows** from https://git-scm.com/download/win.
3. Clone the repository (including the `unitree_ros` submodule if needed):

```powershell
git clone --recursive https://github.com/Yeswinsabestiyan/CameraBot-.git
cd CameraBot-
```

4. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## 6. Python Dependency Installation

With your virtual environment activated, install the required packages from `requirements.txt`:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 7. MediaPipe Model Setup

The Pose Landmarker model is stored at `scripts/pose_landmarker_lite.task`. All tracking scripts resolve this path relative to the `scripts/` folder, so they work from any working directory. If the file is missing, `ensure_pose_landmarker_model()` in `scripts/g1_common.py` automatically downloads it on first run.

## 8. How to Launch Keyboard Control Simulation

Run the keyboard controller to test each right-arm joint manually (while legs, waist, and left arm hold a stable standing pose):

```powershell
python scripts\keyboard_control_right_arm.py
```

**Keyboard controls (in MuJoCo viewer):**
- `W` / `S`: Right shoulder pitch (backward / forward raise)
- `A` / `D`: Right shoulder roll (inward / sideways raise)
- `Q` / `E`: Right shoulder yaw (manual test)
- `Z` / `X`: Right elbow (extend / flex)
- `C` / `V`: Right wrist roll (manual test)
- `SPACE`: Reset right-arm targets to `0.0 rad`
- `ESC`: Exit

## 9. How to Launch Webcam Tracking and MuJoCo Control

Stand facing your webcam with your right shoulder, elbow, and wrist clearly visible, then run:

```powershell
python scripts\pose_to_mujoco.py
```

(Optional: start recording immediately with `python scripts\pose_to_mujoco.py --record`.)

To preview webcam landmark detection without MuJoCo:

```powershell
python scripts\webcam_pose_tracker.py
```

**Live tracking features:**
- **FPS overlay:** Displayed at the bottom-left of the webcam window.
- **TRACKING LOST protection:** If your right arm leaves the frame or visibility drops, `TRACKING LOST` appears on screen, invalid targets are ignored, the robot freezes at its last valid target, and tracking resumes smoothly when your arm returns.
- **Quit:** Press `q` in the webcam window or `ESC` in the MuJoCo viewer.

## 10. Neutral Pose Calibration Instructions

1. Launch `python scripts\pose_to_mujoco.py`.
2. Press `C` (in either the MuJoCo viewer or the webcam window) to start calibration.
3. Hold your right arm hanging naturally at your side in clear view of the webcam.
4. Wait for a valid visible pose to be captured (up to 5 seconds).
5. The terminal and HUD confirm success and save offsets to `config/neutral_pose.json` (creating `config/` automatically if needed). If your right arm is not clearly visible within 5 seconds, calibration cancels safely without overwriting previous offsets.

Saved calibration loads automatically on startup; missing or malformed calibration files fall back safely to zero offsets.

## 11. Session Recording and Replay Instructions

### Recording a session
- Start `python scripts\pose_to_mujoco.py` and press `R` (in the MuJoCo viewer or webcam window) to start or stop recording, or pass `--record` at launch.
- Recordings are saved as CSV files inside `recordings/` (e.g., `recordings/session_YYYYMMDD_HHMMSS.csv`) containing timestamps, 3D shoulder/elbow/wrist world landmarks, raw calculated angles, final commanded joint targets, and tracking status (`TRACKING` / `TRACKING_LOST`).

### Replaying a session
Replay runs separately from live webcam tracking using `scripts/replay_session.py`:

```powershell
# Replay the most recent recording in recordings/
python scripts\replay_session.py

# Replay a specific CSV file at 1.5x speed
python scripts\replay_session.py recordings\session_20261208_120000.csv --speed 1.5

# List available recordings
python scripts\replay_session.py --list
```

## 12. Troubleshooting

- **Could not open webcam:** Close other apps using the camera (Zoom, Teams, Camera app) and check Windows camera privacy settings (`Settings -> Privacy & security -> Camera`).
- **Arm shows `TRACKING LOST`:** Ensure good lighting, step back so your torso and full right arm (shoulder, elbow, wrist) fit inside the frame, and wait a moment for MediaPipe tracking to lock on.
- **MuJoCo viewer does not open:** Verify `mujoco==4.1.0` is installed in the active virtual environment and your GPU/OpenGL drivers are up to date.
- **Run automated diagnostics (no webcam required):**
  ```powershell
  python scripts\test_pose_mapping.py
  python scripts\verify_model_viewer.py
  ```

## 13. Current Part 1 Limitations

- **Fixed-base standing:** The G1 pelvis is fixed to the world (`pos="0 0 0.793"`) so the robot does not fall while Part 1 focuses on upper-body arm imitation (locomotion and balancing are out of scope).
- **Unobservable DOFs:** With only 3 tracked landmarks (shoulder, elbow, wrist), `right_shoulder_yaw_joint` and `right_wrist_roll_joint` cannot be observed reliably and are held at `0.0 rad` during webcam tracking (both remain controllable via keyboard in `keyboard_control_right_arm.py`).
- **Single-arm tracking & no gripper/collision avoidance yet:** Only the right arm is tracked; object grasping and self-collision safety belong to Part 2.

## 14. Part 2 Development Boundary

- **Part 1 Baseline (`v1.0`):** Part 1 is the stable right-arm webcam tracking and MuJoCo teleoperation baseline.
- **Planned Part 2 Scope:** Part 2 will add a gripper, table, cup, MediaPipe hand tracking, grasp logic, and body-collision / joint-speed safety limits.
- **Compatibility Requirement:** Any new Part 2 features must preserve and must not break existing Part 1 tracking, keyboard control, standing stabilization, calibration, or recording/replay functionality.
- **Workflow Separation:** Part 2 development will take place separately in Claude Code starting from this `v1.0` baseline.

