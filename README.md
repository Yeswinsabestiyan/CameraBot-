# CameraBot

Real-time webcam-to-MuJoCo bilateral arm teleoperation for the Unitree G1 23-DOF humanoid robot (with integrated left and right Dex1 grippers) using OpenCV, MediaPipe Pose, and MuJoCo 4.1.0 on Windows.

---

## 1. Project Overview

CameraBot tracks **both arms and both hands simultaneously** using a standard laptop/USB webcam and mirrors shoulder pitch, shoulder roll, elbow motion, and hand open/fist grip onto a fixed-base Unitree G1 robot in MuJoCo. Both the right and left wrists are equipped with Unitree **Dex1 two-finger parallel grippers** controlled live by webcam hand tracking (with keyboard control also available).

## 2. Completed Features & Roadmap

### Completed
- **Part 1 Baseline (Right-Arm Teleoperation):**
  - Fixed-base Unitree G1 standing stabilization (`assets/g1_23dof.xml`, shared controller in `scripts/g1_common.py`).
  - 3D world-landmark pose-to-joint mapping, neutral-pose calibration (`config/neutral_pose.json`), tracking-loss freeze with smooth resume, CSV recording/replay, and single-arm keyboard control (`scripts/keyboard_control_right_arm.py`).
- **Part 2 (Bilateral Arm Mimic & Hand-Controlled Dex1 Grippers):**
  - **Both Dex1 grippers integrated:** Left and right Dex1 two-finger prismatic grippers (`27` actuated DOFs total: 23 body/arm + 2 right gripper + 2 left gripper), controllable live via webcam hand tracking or manually via keyboard (`scripts/keyboard_control_both_arms.py` and `scripts/keyboard_control_right_arm.py`).
  - **Simultaneous bilateral webcam tracking (`scripts/pose_to_mujoco.py`):** Tracks both arms concurrently via `map_pose_to_joints()` with independent per-arm visibility (`check_bilateral_landmark_visibility()`), independent `TRACKING LOST` freeze, smooth resume ramps, configurable **One Euro filtering** on both 3D pose landmarks and joint targets (`OneEuroFilter`, `LandmarkOneEuroFilter`), adaptive every-second-frame Hand Landmarker scheduling (`<25 FPS`), and bilateral neutral-pose calibration.
  - **Calibrated bilateral hand-to-gripper control (`scripts/pose_to_mujoco.py`):** Uses MediaPipe Hand Landmarker (`scripts/hand_landmarker.task`) to compute normalized hand closedness for each hand, matches hands to wrists independently, supports `O` / `F` per-hand open/fist calibration persisted to `config/hand_calibration.json`, and holds last gripper position on hand loss.
  - **Bilateral recording and replay (`scripts/replay_session.py`):** Records and replays both right and left arm targets, gripper finger targets, hand closedness/calibration metadata, and per-arm tracking statuses (backward-compatible with Part 1 single-arm CSVs).

### Remaining Roadmap
- **Waist & lower-body tracking:** Waist yaw, leg tracking, or full-body balance/locomotion (pelvis is currently fixed-base standing).
- **Sensor fusion & evaluation:** Virtual IMU + camera sensor fusion and trajectory error comparison against ground truth.

## 3. Technologies Used

- **Physics Simulation:** MuJoCo `4.1.0` (`mujoco`, `mujoco.viewer`)
- **Robot Model:** Unitree G1 23-DOF fixed-base MJCF with left & right Dex1 grippers (`assets/g1_23dof.xml`)
- **Pose & Hand Estimation:** MediaPipe Pose Landmarker (`pose_landmarker_full.task` default, configurable `lite` / `full` / `heavy` via `--pose-model` or `CAMERABOT_POSE_MODEL`; `pose_world_landmarks` for 3D geometry) and MediaPipe Hand Landmarker (`hand_landmarker.task`, 21 landmarks per hand)
- **Video & HUD:** OpenCV (`opencv-python`)
- **Math:** NumPy (`numpy`)

## 4. Repository Structure

```text
P4_camerabot/
├── assets/
│   ├── g1_23dof.xml                   # Fixed-base Unitree G1 23-DOF + dual Dex1 grippers MJCF
│   └── meshes/                        # G1 and Dex1 STL mesh assets
├── config/
│   ├── neutral_pose.json              # Saved bilateral arm neutral pose offsets (auto-created)
│   ├── hand_calibration.json          # Saved per-hand open/fist closedness calibration (auto-created)
│   ├── waist_calibration.json         # Saved waist neutral yaw calibration (auto-created)
│   ├── leg_calibration.json           # Saved direct-mode leg neutral offsets (auto-created)
│   └── ik_leg_calibration.json        # Saved IK-mode human leg proportions (auto-created)
├── recordings/                        # Saved bilateral CSV tracking sessions (auto-created, gitignored)
├── scripts/
│   ├── g1_common.py                   # Shared paths, G1 controller, bilateral mapping, hand/waist/leg math, calibration I/O
│   ├── g1_ik_solver.py                # Numerical 6-DOF Damped Least Squares IK solver for G1 legs
│   ├── pose_to_mujoco.py              # Live webcam pose + hand + waist + leg tracking -> MuJoCo G1 + CSV recording
│   ├── keyboard_control_both_arms.py  # Manual keyboard control for both arms + both Dex1 grippers
│   ├── keyboard_control_right_arm.py  # Manual keyboard control for right arm + right Dex1 gripper
│   ├── replay_session.py              # Replay recorded bilateral/IK/Part 1 CSV sessions in MuJoCo
│   ├── webcam_pose_tracker.py         # Standalone webcam pose + right-arm angle preview
│   ├── test_pose_mapping.py           # Automated validation suite (arms, hands, waist, direct legs, accuracy)
│   ├── test_g1_ik_solver.py           # Dedicated automated validation suite for 6-DOF IK leg tracking
│   ├── verify_model_viewer.py         # Mesh, actuator, joint limit & stability check
│   ├── test_g1_load.py                # Quick MJCF inspection script
│   ├── pose_landmarker_full.task      # MediaPipe Pose Landmarker Full model (default)
│   ├── pose_landmarker_lite.task      # MediaPipe Pose Landmarker Lite model (optional)
│   └── hand_landmarker.task           # MediaPipe Hand Landmarker model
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

The default Pose Landmarker model (`scripts/pose_landmarker_full.task`) and Hand Landmarker model (`scripts/hand_landmarker.task`) are stored in `scripts/`. All tracking scripts resolve these paths relative to `scripts/`, so they work from any working directory. If a model file is missing, `ensure_pose_landmarker_model()` / `ensure_hand_landmarker_model()` in `scripts/g1_common.py` automatically downloads it on first run.

You can switch Pose Landmarker model variants (`lite`, `full`, or `heavy`) via CLI or environment variable:

```powershell
python scripts\pose_to_mujoco.py --pose-model full   # Default (higher landmark accuracy)
python scripts\pose_to_mujoco.py --pose-model lite   # Lighter fallback
$env:CAMERABOT_POSE_MODEL="lite"; python scripts\pose_to_mujoco.py
```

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

## 9. Camera Placement & How to Launch Webcam Tracking

### Recommended Camera Placement
For accurate, low-jitter MediaPipe pose, hand, and leg tracking:
- **Camera angle:** Place the camera **directly in front** of the user (avoid side-facing or rear-facing camera positions).
- **Height:** Position the camera at approximately **chest height** (or mid-torso if tracking full-body standing motion).
- **Distance & framing (upper body vs full-body legs):**
  - **Upper-body & hands (`1.5–2.0 m`):** Keep your **shoulders, hips, and both arms** clearly visible inside the frame.
  - **Full-body including leg tracking (`2.0–2.5 m`):** Stand far enough back that **shoulders, hips, knees, and ankles** of the tracked leg(s) are all completely inside the camera image (`~2%` inset from frame edges, wearing visible contrasting footwear/clothing and good floor lighting).
  - **Seated / desk safety:** If ankles are cropped below the image edge or visibility is too low, CameraBot intentionally keeps legs in the safe standing pose and shows the exact rejection reason per leg on the HUD (`OUT_OF_FRAME(ank)`, `LOW_VIS(...)`, `BAD_3D_VEC`, or `NO_POSE`).
- **Line of sight:** Avoid furniture, overlapping objects, or body parts blocking landmarks (such as elbows or wrists behind the torso).

### Launching Webcam Tracking and MuJoCo Control
Stand facing your webcam under the conditions above, then run either leg-tracking mode:

- **Direct leg-mapping mode (default):** Maps hip pitch, hip roll, and knee directly from segment angles (3 active DOFs/leg).
  ```powershell
  python scripts\pose_to_mujoco.py
  # Explicit form:
  python scripts\pose_to_mujoco.py --leg-mode direct
  ```
- **6-DOF IK leg-tracking mode:** Uses Damped Least Squares Inverse Kinematics (`scripts/g1_ik_solver.py`) scaled by calibrated human thigh/shin proportions to drive all 6 joints per leg (`hip_pitch`, `hip_roll`, `hip_yaw`, `knee`, `ankle_pitch`, `ankle_roll`).
  ```powershell
  python scripts\pose_to_mujoco.py --leg-mode ik
  ```

Optional flags:
- `--record`: start CSV session recording immediately.
- `--waist`: unlock live waist yaw tracking at startup (otherwise locked neutral `0.0 rad` until `'T'` is pressed).
- `--pose-model {lite,full,heavy}`: choose the MediaPipe Pose Landmarker variant (default: `full`).

To preview right-arm webcam landmark detection without MuJoCo:

```powershell
python scripts\webcam_pose_tracker.py
```

**Live webcam & MuJoCo keyboard controls:**
- `C`: Calibrate neutral standing pose for **both arms** (`config/neutral_pose.json`).
- `O` / `F`: Capture 1-second multi-frame **open hand** / **fist** calibration (`config/hand_calibration.json`).
- `T`: Toggle live **waist yaw** tracking & torso compensation on/off (`locked neutral` vs `live`).
- `W`: Calibrate **waist yaw** neutral offset (`config/waist_calibration.json`).
- `L`: Calibrate **direct-mode legs** (`config/leg_calibration.json`), or triggers IK proportion calibration when running `--leg-mode ik`.
- `I`: Calibrate **IK leg proportions** (`hip_to_knee` and `knee_to_ankle` lengths saved to `config/ik_leg_calibration.json`, IK mode).
- `R`: Start / stop CSV session recording (`recordings/session_*.csv`).
- `q` (webcam window) or `ESC` (MuJoCo viewer): Exit.

**Live bilateral tracking features:**
- **Independent arm visibility & HUD:** Right arm skeleton/HUD renders green when tracking (`R Pitch / Roll / Elbow`), left arm renders cyan (`L Pitch / Roll / Elbow`), and either arm turns red (`RIGHT: TRACKING LOST` / `LEFT: TRACKING LOST`) independently if hidden.
- **Independent hand-to-gripper control:** Each detected hand maps normalized fingertip-to-wrist closedness to its corresponding Dex1 gripper (`R HAND` / `L HAND` HUD shows raw closedness, normalized closedness, gripper `%`, and calibration range). Hiding a hand freezes that claw at its last position while the other continues tracking.
- **Independent `TRACKING LOST` protection:** Hiding one arm freezes only that arm at its last valid target while the other arm keeps tracking; hiding both freezes both. When a hidden arm returns, its smoothing alpha ramps back up smoothly to prevent jumps.
- **FPS, model & adaptive hand cadence overlays:** Displayed at the bottom of the webcam window (`FPS | Pose: full | Hand: 1/1 frames` or `1/2 frames` when FPS drops below 25).
- **One Euro smoothing:** Separate `OneEuroFilter` instances filter 3D landmarks and per-joint targets to minimize stationary jitter while responding quickly to fast arm movements.
- **Quit:** Press `q` in the webcam window or `ESC` in the MuJoCo viewer.

## 10. Neutral Pose & Hand Calibration Instructions

### Neutral Arm Pose (`C` key)
1. Launch `python scripts\pose_to_mujoco.py`.
2. Press `C` (in either the MuJoCo viewer or the webcam window) to start calibration.
3. Hold **both** arms hanging naturally at your sides in clear view of the webcam.
4. Wait for a valid visible pose for both arms to be captured (up to 5 seconds).
5. The terminal and HUD display confirmation (`ARM CAL SAVED: Neutral pose calibrated (R+L)`) and save offsets for both arms to `config/neutral_pose.json` (creating `config/` automatically if needed). You can recalibrate at any time without restarting; hand calibration in `config/hand_calibration.json` stays separate and untouched. If both arms are not clearly visible within 5 seconds, calibration times out safely without overwriting previous offsets.

### Hand Open / Fist Calibration (`O` / `F` keys)
1. While `pose_to_mujoco.py` is tracking your hand(s), hold one or both hands **open** and press `O` (in either the webcam window or MuJoCo viewer) to capture open-hand calibration.
2. Close one or both hands into a **fist** and press `F` to capture fist calibration.
3. Calibration updates independently for whichever hand(s) are currently detected and persists to `config/hand_calibration.json`.

### IK Leg-Proportion Calibration (`I` key in `--leg-mode ik`)
1. Launch `python scripts\pose_to_mujoco.py --leg-mode ik` and stand **2.0–2.5 m** back so your **shoulders, hips, knees, and ankles** are clearly inside the webcam frame (`TRACKING` on HUD).
2. Stand naturally upright facing the camera with both legs visible and feet shoulder-width apart.
3. Press `I` (or `L`) in either the MuJoCo viewer or webcam window.
4. Your human thigh (`hip -> knee`) and shin (`knee -> ankle`) lengths are measured, saved to `config/ik_leg_calibration.json`, and applied smoothly to scale your leg motion into G1 geometry without sudden jumps.

Saved calibrations load automatically on startup; missing or malformed files fall back safely to defaults.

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
  python scripts\test_g1_ik_solver.py
  python scripts\verify_model_viewer.py
  ```

## 13. Current Limitations

- **Fixed-base pelvis (no dynamic locomotion or balance):** The G1 pelvis is fixed in space (`pos="0 0 0.793"`) so the robot cannot fall over or step across the floor while tracking upper-body and lower-body leg motions relative to the pelvis. Squatting, knee bending, and leg raises reproduce relative hip-to-foot kinematics rather than whole-body CoM balance or walking.
- **Unobservable arm DOFs:** With 3 tracked landmarks per arm (shoulder, elbow, wrist) plus elbow-to-wrist plane hints, `wrist_roll_joint` on both arms is held at `0.0 rad` during webcam tracking (all remain controllable via keyboard in `keyboard_control_both_arms.py`).
- **Monocular 2D/3D webcam depth ambiguity:** Because MediaPipe estimates 3D depth from a single monocular camera, full-body leg tracking requires hips, knees, and ankles to stay inside the camera frame (`2.0–2.5 m`).
- **Grippers:** Both Dex1 grippers are integrated and controlled live by webcam hand tracking (with keyboard control via `keyboard_control_both_arms.py` / `keyboard_control_right_arm.py` as well).
- **No self-collision avoidance:** Body-collision and self-contact torques are not filtered automatically during live webcam teleoperation.
