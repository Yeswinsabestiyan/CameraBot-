# CameraBot

Real-time webcam-to-MuJoCo bilateral arm teleoperation for the Unitree G1 23-DOF humanoid robot (with integrated left and right Dex1 grippers) using OpenCV, MediaPipe Pose, and MuJoCo 4.1.0 on Windows.

---

## 1. Project Overview

CameraBot tracks **both arms simultaneously** using a standard laptop/USB webcam and mirrors shoulder pitch, shoulder roll, and elbow motion onto a fixed-base Unitree G1 robot in MuJoCo. Both the right and left wrists are equipped with Unitree **Dex1 two-finger parallel grippers** (currently keyboard-controlled).

## 2. Completed Features & Roadmap

### Completed
- **Part 1 Baseline (Right-Arm Teleoperation):**
  - Fixed-base Unitree G1 standing stabilization (`assets/g1_23dof.xml`, shared controller in `scripts/g1_common.py`).
  - 3D world-landmark pose-to-joint mapping, neutral-pose calibration (`config/neutral_pose.json`), tracking-loss freeze with smooth resume, CSV recording/replay, and single-arm keyboard control (`scripts/keyboard_control_right_arm.py`).
- **Part 2 (Bilateral Arm Mimic & Dex1 Grippers):**
  - **Both Dex1 grippers integrated:** Left and right Dex1 two-finger prismatic grippers (`27` actuated DOFs total: 23 body/arm + 2 right gripper + 2 left gripper), controllable via keyboard (`scripts/keyboard_control_both_arms.py` and `scripts/keyboard_control_right_arm.py`).
  - **Simultaneous bilateral webcam tracking (`scripts/pose_to_mujoco.py`):** Tracks both arms concurrently via `map_pose_to_joints()` with independent per-arm visibility (`check_bilateral_landmark_visibility()`), independent `TRACKING LOST` freeze, smooth resume ramps, EMA smoothing, and bilateral neutral-pose calibration.
  - **Bilateral recording and replay (`scripts/replay_session.py`):** Records and replays both right and left arm targets and per-arm tracking statuses (backward-compatible with Part 1 single-arm CSVs).

### Remaining Roadmap
- **Webcam hand / finger tracking:** MediaPipe Hands (or fist/pinch gesture control) to open and close the Dex1 grippers from camera input (not implemented yet; grippers are currently keyboard-controlled).
- **Waist & lower-body tracking:** Waist yaw, leg tracking, or full-body balance/locomotion (pelvis is currently fixed-base standing).
- **Sensor fusion & evaluation:** Virtual IMU + camera sensor fusion and trajectory error comparison against ground truth.

## 3. Technologies Used

- **Physics Simulation:** MuJoCo `4.1.0` (`mujoco`, `mujoco.viewer`)
- **Robot Model:** Unitree G1 23-DOF fixed-base MJCF with left & right Dex1 grippers (`assets/g1_23dof.xml`)
- **Pose Estimation:** MediaPipe Pose Landmarker `1.3.0+` (`pose_landmarker_lite.task`, `pose_world_landmarks` for 3D geometry)
- **Video & HUD:** OpenCV (`opencv-python`)
- **Math:** NumPy (`numpy`)

## 4. Repository Structure

```text
P4_camerabot/
├── assets/
│   ├── g1_23dof.xml                   # Fixed-base Unitree G1 23-DOF + dual Dex1 grippers MJCF
│   └── meshes/                        # G1 and Dex1 STL mesh assets
├── config/
│   └── neutral_pose.json              # Saved bilateral neutral calibration offsets (auto-created)
├── recordings/                        # Saved bilateral CSV tracking sessions (auto-created, gitignored)
├── scripts/
│   ├── g1_common.py                   # Shared paths, G1 controller, bilateral mapping & visibility, calibration I/O
│   ├── pose_to_mujoco.py              # Live bilateral webcam tracking -> MuJoCo G1 control + CSV recording
│   ├── keyboard_control_both_arms.py  # Manual keyboard control for both arms + both Dex1 grippers
│   ├── keyboard_control_right_arm.py  # Manual keyboard control for right arm + right Dex1 gripper
│   ├── replay_session.py              # Replay recorded bilateral (or Part 1) CSV sessions in MuJoCo
│   ├── webcam_pose_tracker.py         # Standalone webcam pose + right-arm angle preview
│   ├── test_pose_mapping.py           # Automated validation suite (Part 1, grippers, bilateral & independent tracking)
│   ├── verify_model_viewer.py         # Mesh, actuator, joint limit & stability check
│   ├── test_g1_load.py                # Quick MJCF inspection script
│   └── pose_landmarker_lite.task      # MediaPipe Pose Landmarker model
├── unitree_ros/                       # Upstream Unitree ROS description submodule (reference)
├── G1_Arm_Simulation_3_Parts.docx     # 3-part project plan document
├── requirements.txt                   # Python dependencies
├── test_mujoco.py                     # Minimal MuJoCo sanity check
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

### Both Arms + Both Dex1 Grippers (Recommended)
Run the bilateral keyboard controller to test all 5 joints per arm and open/close both Dex1 grippers:

```powershell
python scripts\keyboard_control_both_arms.py
```

**Keyboard controls (in MuJoCo viewer):**
- **Right arm:**
  - `W` / `S`: Right shoulder pitch (backward / forward raise)
  - `A` / `D`: Right shoulder roll (inward / sideways raise)
  - `Q` / `E`: Right shoulder yaw (manual test)
  - `Z` / `X`: Right elbow (extend / flex)
  - `C` / `V`: Right wrist roll (manual test)
  - `B` / `N`: Right Dex1 gripper open / close
- **Left arm:**
  - `I` / `K`: Left shoulder pitch (backward / forward raise)
  - `J` / `L`: Left shoulder roll (inward / sideways raise)
  - `U` / `O`: Left shoulder yaw (manual test)
  - `,` / `.`: Left elbow (extend / flex)
  - `;` / `'`: Left wrist roll (manual test)
  - `[` / `]`: Left Dex1 gripper open / close
- **Global:**
  - `SPACE`: Reset both arms to `0.0 rad` and open both grippers
  - `ESC`: Exit

### Right Arm + Right Gripper Only
```powershell
python scripts\keyboard_control_right_arm.py
```
Controls: `W/S`, `A/D`, `Q/E`, `Z/X`, `C/V`, `B`/`N` (right gripper open/close), `SPACE` (reset), `ESC` (exit).

## 9. How to Launch Webcam Tracking and MuJoCo Control

Stand facing your webcam with both shoulders, elbows, and wrists clearly visible, then run:

```powershell
python scripts\pose_to_mujoco.py
```

(Optional: start recording immediately with `python scripts\pose_to_mujoco.py --record`.)

To preview right-arm webcam landmark detection without MuJoCo:

```powershell
python scripts\webcam_pose_tracker.py
```

**Live bilateral tracking features:**
- **Independent arm visibility & HUD:** Right arm skeleton/HUD renders green when tracking (`R Pitch / Roll / Elbow`), left arm renders cyan (`L Pitch / Roll / Elbow`), and either arm turns red (`RIGHT: TRACKING LOST` / `LEFT: TRACKING LOST`) independently if hidden.
- **Independent `TRACKING LOST` protection:** Hiding one arm freezes only that arm at its last valid target while the other arm keeps tracking; hiding both freezes both. When a hidden arm returns, its smoothing alpha ramps back up smoothly to prevent jumps.
- **FPS & REC overlays:** Displayed on the webcam window.
- **Quit:** Press `q` in the webcam window or `ESC` in the MuJoCo viewer.

## 10. Neutral Pose Calibration Instructions

1. Launch `python scripts\pose_to_mujoco.py`.
2. Press `C` (in either the MuJoCo viewer or the webcam window) to start calibration.
3. Hold **both** arms hanging naturally at your sides in clear view of the webcam.
4. Wait for a valid visible pose for both arms to be captured (up to 5 seconds).
5. The terminal and HUD confirm success and save offsets for both arms to `config/neutral_pose.json` (creating `config/` automatically if needed). If both arms are not clearly visible within 5 seconds, calibration cancels safely without overwriting previous offsets.

Saved calibration loads automatically on startup; missing or malformed calibration files fall back safely to zero offsets.

## 11. Session Recording and Replay Instructions

### Recording a session
- Start `python scripts\pose_to_mujoco.py` and press `R` (in the MuJoCo viewer or webcam window) to start or stop recording, or pass `--record` at launch.
- Recordings are saved as CSV files inside `recordings/` (e.g., `recordings/session_YYYYMMDD_HHMMSS.csv`) containing timestamps, right and left 3D shoulder/elbow/wrist world landmarks, raw calculated angles, commanded joint targets, and independent `right_tracking_status` / `left_tracking_status` (`TRACKING` / `TRACKING_LOST`).

### Replaying a session
Replay runs separately from live webcam tracking using `scripts/replay_session.py`:

```powershell
# Replay the most recent recording in recordings/
python scripts\replay_session.py

# Replay a specific CSV file at 1.5x speed
python scripts\replay_session.py recordings\session_20261209_120000.csv --speed 1.5

# List available recordings
python scripts\replay_session.py --list

# Headless replay check (no viewer window)
python scripts\replay_session.py --headless
```

## 12. Troubleshooting

- **Could not open webcam:** Close other apps using the camera (Zoom, Teams, Camera app) and check Windows camera privacy settings (`Settings -> Privacy & security -> Camera`).
- **Arm shows `TRACKING LOST`:** Ensure good lighting, step back so your torso and full arms (shoulders, elbows, wrists) fit inside the frame, and wait a moment for MediaPipe tracking to lock on.
- **MuJoCo viewer does not open:** Verify `mujoco==4.1.0` is installed in the active virtual environment and your GPU/OpenGL drivers are up to date.
- **Run automated diagnostics (no webcam required):**
  ```powershell
  python scripts\test_g1_load.py
  python scripts\test_pose_mapping.py
  python scripts\verify_model_viewer.py
  ```

## 13. Current Limitations

- **Fixed-base standing:** The G1 pelvis is fixed to the world (`pos="0 0 0.793"`) so the robot remains upright while focusing on upper-body teleoperation (waist yaw, leg tracking, and balancing are not implemented yet).
- **Unobservable DOFs:** With 3 tracked landmarks per arm (shoulder, elbow, wrist), `shoulder_yaw_joint` and `wrist_roll_joint` on both arms are held at `0.0 rad` during webcam tracking (all remain controllable via keyboard in `keyboard_control_both_arms.py`).
- **Keyboard-only grippers:** Both Dex1 grippers are integrated and controllable via keyboard (`B`/`N` for right, `[`/`]` for left), while webcam hand/finger tracking for claws is not implemented yet.
- **No self-collision avoidance:** Body-collision and joint-velocity safety limits are not yet enforced during live webcam tracking.
