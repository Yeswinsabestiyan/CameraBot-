# Stage 3 - G1 Waist Yaw Tracking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement waist yaw tracking from webcam pose landmarks using MediaPipe landmarks 11, 12, 23, 24 (shoulders and hips) to control the G1 `waist_yaw_joint` while preventing double rotation of arm tracking.

**Architecture:** Add waist tracking as a new independent module in `g1_common.py` with its own calibration, mapping, and smoothing. Integrate into `pose_to_mujoco.py` vision and control loops with torso-yaw compensation for arm angle calculation. Update CSV recording and replay to include waist data.

**Tech Stack:** MediaPipe Pose Landmarker (VIDEO mode), MuJoCo 4.1.0, NumPy, existing bilateral arm/hand tracking pipeline

**Spec:** Stage 3 requirements in pasted_content (user message)

## Global Constraints

- Preserve all Stage 1 and Stage 2 functionality (right/left arm tracking, hand/gripper control, calibration, CSV recording/replay)
- Use existing calibration file pattern (JSON in config/) for waist neutral pose
- CSV format must remain compatible with Part 1 (right arm only), bilateral, and Stage 2 formats
- Never pass NaN or Inf to MuJoCo
- Waist joint limits: ±2.618 rad from MJCF (use conservative ±1.0 rad initial limit)
- Apply EMA smoothing and deadband around neutral
- Hold last valid waist target on tracking loss, resume smoothly
- Mirror webcam coordinates correctly (shoulder/hip indices swap due to flip)

## Review Focus

1. **Double rotation**: When torso rotates, shoulder landmarks move - arm tracking must compensate by transforming shoulder/elbow/wrist into torso-relative frame before computing arm joint angles
2. **Angle wrapping**: Torso twist calculation must handle ±π boundary correctly using `np.arctan2` difference normalization
3. **Missing landmarks**: Shoulder or hip landmarks may be occluded - waist tracking must become invalid and hold last target
4. **Old CSV compatibility**: Replay must work with Part 1, bilateral, and Stage 2 CSVs that lack waist columns (default to neutral waist)
5. **Calibration isolation**: Waist calibration must not overwrite arm/hand calibration data in config files

---

### Task 1: Add Waist Tracking Constants and Calibration I/O in `g1_common.py`

**Files:**
- Modify: `scripts/g1_common.py`

**Interfaces:**
- Consumes: None (new module additions)
- Produces: `WAIST_YAW_JOINT`, `DEFAULT_WAIST_CALIBRATION`, `WAIST_CALIBRATION_FILE`, `compute_waist_yaw_from_landmarks()`, `load_waist_calibration()`, `save_waist_calibration()`

- [ ] **Step 1: Add waist constants and joint definition**

```python
# Add near line 69 (after LEFT_GRIPPER_JOINTS)
WAIST_YAW_JOINT = "waist_yaw_joint"

# Add conservative limit (model allows ±2.618, use ±1.0 for safety)
WAIST_YAW_LIMIT = 1.0
WAIST_DEADBAND = 0.05  # rad (~3 deg)
WAIST_EMA_ALPHA = 0.25
WAIST_MAX_SPEED = 2.0  # rad/s
```

- [ ] **Step 2: Add waist calibration defaults and file path**

```python
# Add after HAND_CALIBRATION_FILE (line 67)
DEFAULT_WAIST_CALIBRATION = {"neutral_waist_yaw": 0.0}
WAIST_CALIBRATION_FILE = os.path.join(PROJECT_ROOT, "config", "waist_calibration.json")
```

- [ ] **Step 3: Implement `compute_waist_yaw_from_landmarks(world_landmarks)`**

Input: MediaPipe world landmarks (33 landmarks), returns torso twist in radians or None if invalid
- Get landmarks 11, 12 (shoulders), 23, 24 (hips)
- Validate visibility and finite coordinates
- Compute shoulder line vector: right_shoulder - left_shoulder (in image coordinates: 11 - 12)
- Compute hip line vector: right_hip - left_hip (23 - 24)
- Project both to horizontal plane (ignore z), compute angles with `np.arctan2(y, x)`
- Torso twist = shoulder_angle - hip_angle, normalize to [-π, π] using `np.arctan2(sin, cos)`
- Return float or None if any landmark missing/low visibility

- [ ] **Step 4: Implement `load_waist_calibration()` and `save_waist_calibration()`**

Follow pattern from `load_calibration`/`save_calibration` - validate finite values, create parent dirs, fallback to defaults on error

---

### Task 2: Add Waist Tracker Class in `g1_common.py`

**Files:**
- Modify: `scripts/g1_common.py`

**Interfaces:**
- Consumes: `compute_waist_yaw_from_landmarks`, calibration loading
- Produces: `WaistTracker` class with `update()`, `get_target()`, `reset()` methods

- [ ] **Step 1: Write failing test for WaistTracker**

```python
def test_waist_tracker_basic():
    tracker = WaistTracker()
    assert tracker.get_target() == 0.0
    # Update with valid twist
    tracker.update(0.5, now=1.0, valid=True)
    assert tracker.get_target() > 0.0
    # Update with invalid -> hold
    tracker.update(0.0, now=1.5, valid=False)
    assert abs(tracker.get_target() - 0.5) < 0.01  # held
```

- [ ] **Step 2: Implement `WaistTracker` class**

```python
class WaistTracker:
    def __init__(self, neutral_offset=0.0, limit=WAIST_YAW_LIMIT, deadband=WAIST_DEADBAND):
        self.neutral_offset = neutral_offset
        self.limit = limit
        self.deadband = deadband
        self.smoothed_target = 0.0
        self.last_valid_time = 0.0
        self.tracking_active = False
        self.was_tracking_lost = True
        self.prev_twist = 0.0

    def update(self, raw_twist, now, valid):
        # If valid: apply deadband, EMA smoothing, clamp to limits, update time
        # If invalid: check timeout (0.5s), hold last target
        pass

    def get_target(self):
        return self.smoothed_target

    def reset(self):
        self.smoothed_target = 0.0
        self.prev_twist = 0.0
```

- [ ] **Step 3: Add angle wrapping helper**

```python
def normalize_angle(angle):
    """Normalize angle to [-pi, pi]."""
    return float(np.arctan2(np.sin(angle), np.cos(angle)))
```

---

### Task 3: Integrate Waist Tracking into Vision Thread in `pose_to_mujoco.py`

**Files:**
- Modify: `scripts/pose_to_mujoco.py`

**Interfaces:**
- Consumes: `compute_waist_yaw_from_landmarks`, `WaistTracker`, `load_waist_calibration`
- Produces: Waist yaw target computed in vision thread, passed to control loop via queue

- [ ] **Step 1: Import new waist functions/classes**

Add imports from `g1_common`: `WAIST_YAW_JOINT`, `compute_waist_yaw_from_landmarks`, `WaistTracker`, `load_waist_calibration`, `WAIST_CALIBRATION_FILE`

- [ ] **Step 2: Initialize waist tracker in main()**

```python
waist_calibration = load_waist_calibration()
waist_tracker = WaistTracker(neutral_offset=waist_calibration.get("neutral_waist_yaw", 0.0))
```

- [ ] **Step 3: Compute waist twist in vision thread**

In vision thread, after pose detection:
```python
raw_waist_twist = compute_waist_yaw_from_landmarks(world_landmarks)
waist_tracker.update(raw_waist_twist, now, valid=raw_waist_twist is not None)
```

- [ ] **Step 4: Add waist target to queue payload**

Extend payload tuple to include `waist_target` (float or None)

- [ ] **Step 5: Add waist calibration key handler ('W' key)**

Similar to 'C' key but for waist - capture current torso twist as neutral offset

---

### Task 4: Apply Torso Yaw Compensation to Arm Tracking

**Files:**
- Modify: `scripts/g1_common.py` (modify `compute_raw_arm_angles` and `compute_raw_left_arm_angles`)

**Interfaces:**
- Consumes: `waist_yaw` (torso twist estimate)
- Produces: Arm angles computed in torso-relative frame

- [ ] **Step 1: Modify `compute_raw_arm_angles()` to accept optional `waist_yaw=0.0` parameter**

```python
def compute_raw_arm_angles(landmarks, prev_pitch=None, waist_yaw=0.0):
    # If waist_yaw != 0: rotate shoulder/elbow/wrist positions around Z by -waist_yaw
    # to transform into torso-relative frame before computing arm angles
    pass
```

- [ ] **Step 2: Apply rotation compensation**

For right arm (shoulder=11, elbow=13, wrist=15):
```python
if abs(waist_yaw) > 1e-6:
    # Rotation matrix around Z (up axis in robot frame)
    # MediaPipe -> robot: mp_to_robot_vector handles coordinate transform
    # But we need to rotate the 3D positions BEFORE mp_to_robot_vector
    # Actually: landmarks are in MediaPipe world frame. Waist twist is computed in image plane.
    # Better: compute shoulder/elbow/wrist vectors in robot frame, then rotate around Z by -waist_yaw
```

- [ ] **Step 3: Same for `compute_raw_left_arm_angles()`**

- [ ] **Step 4: Update `map_pose_to_joints()` to pass waist_yaw to both arm functions**

---

### Task 5: Integrate Waist Control in Main Control Loop

**Files:**
- Modify: `scripts/pose_to_mujoco.py`

**Interfaces:**
- Consumes: Waist target from queue, `WAIST_YAW_JOINT`
- Produces: Waist joint added to controller step

- [ ] **Step 1: Extract waist target from queue in main loop**

```python
waist_target = payload[...]  # new payload element
```

- [ ] **Step 2: Add waist to standing targets in controller (already in SAFE_STANDING_POSE)**

Verify `waist_yaw_joint` is in `SAFE_STANDING_POSE` (it is, line 170)

- [ ] **Step 3: Add waist PD control in controller step**

In `G1RobotController.apply_controls()`, add waist control:
```python
# Waist yaw control (stabilized)
self._apply_pd("waist_yaw_joint", waist_target, STABILIZED_KP["waist_yaw_joint"], STABILIZED_KD["waist_yaw_joint"])
```

---

### Task 6: Update HUD with Waist Tracking Info

**Files:**
- Modify: `scripts/pose_to_mujoco.py`

**Interfaces:**
- Consumes: `waist_tracker`, `raw_waist_twist`
- Produces: HUD overlay text for waist

- [ ] **Step 1: Add waist HUD state to `hud_state` dict**

```python
hud_state.update({
    "waist_yaw_deg": 0.0,
    "waist_raw_deg": 0.0,
    "waist_tracking": False,
    "waist_cal": 0.0,
})
```

- [ ] **Step 2: Update HUD in vision thread**

```python
with hud_lock:
    hud_state["waist_yaw_deg"] = np.degrees(waist_tracker.get_target())
    hud_state["waist_raw_deg"] = np.degrees(raw_waist_twist) if raw_waist_twist is not None else 0.0
    hud_state["waist_tracking"] = waist_tracker.tracking_active
    hud_state["waist_cal"] = waist_tracker.neutral_offset
```

- [ ] **Step 3: Draw waist HUD on display frame**

Show: "WAIST: raw=X.Y° target=Z.W° cal=N.N" with color coding (green=tracking, red=lost)

---

### Task 7: Extend CSV Recording with Waist Data

**Files:**
- Modify: `scripts/pose_to_mujoco.py`

**Interfaces:**
- Consumes: `CSV_HEADER`, `SessionRecorder.log_frame()`
- Produces: Updated CSV with waist columns

- [ ] **Step 1: Extend `CSV_HEADER`**

Add after line 123 (tracking status):
```python
# Waist data
"waist_raw_twist_rad", "waist_target_rad", "waist_tracking_status", "waist_neutral_cal",
```

- [ ] **Step 2: Update `SessionRecorder.log_frame()` signature**

Add parameters: `waist_raw_twist`, `waist_target`, `waist_tracking_status`, `waist_neutral_cal`

- [ ] **Step 3: Update `log_frame()` implementation**

Write waist values (or "nan"/last valid) similar to arm tracking pattern

- [ ] **Step 4: Update call site in main loop**

Pass waist data when logging

---

### Task 8: Update Replay Session for Waist Data

**Files:**
- Modify: `scripts/replay_session.py`

**Interfaces:**
- Consumes: CSV with optional waist columns
- Produces: Waist targets passed to controller during replay

- [ ] **Step 1: Update `load_recording()` to parse waist columns**

Check if waist columns exist, parse with `_safe_float`, default to 0.0 if missing

- [ ] **Step 2: Add waist to frame dict**

```python
"waist_target": _safe_float(row.get("waist_target_rad"), default=0.0),
"waist_tracking": row.get("waist_tracking_status", "unknown"),
```

- [ ] **Step 3: Update `replay()` to pass waist target to controller**

Add waist to right_targets dict (since it's a single joint, can add to either):
```python
right_targets["waist_yaw_joint"] = frame["waist_target"]
```

- [ ] **Step 4: Verify old CSV compatibility (Part 1, bilateral, Stage 2)**

Test that missing waist columns default to 0.0 (neutral)

---

### Task 9: Add Automated Tests for Waist Tracking

**Files:**
- Modify: `scripts/test_pose_mapping.py`

**Interfaces:**
- Consumes: All waist functions and classes
- Produces: Tests 1-14 from spec

- [ ] **Step 1: Test neutral pose produces ~zero waist yaw**

```python
def test_waist_neutral_pose():
    # Symmetric shoulders and hips -> twist ~0
    lms = make_bilateral_world_landmarks(...)
    # Set shoulders and hips symmetric
    twist = compute_waist_yaw_from_landmarks(lms)
    assert abs(twist) < 0.05
```

- [ ] **Step 2: Test positive torso twist direction**

```python
def test_waist_positive_twist():
    # Right shoulder forward, left shoulder back -> positive twist
```

- [ ] **Step 3: Test negative torso twist direction**

```python
def test_waist_negative_twist():
    # Left shoulder forward, right shoulder back -> negative twist
```

- [ ] **Step 4: Test angle wrapping near ±π**

```python
def test_waist_angle_wrapping():
    # Twist near +pi and -pi should be continuous
```

- [ ] **Step 5: Test deadband around neutral**

```python
def test_waist_deadband():
    tracker = WaistTracker(deadband=0.05)
    tracker.update(0.02, 1.0, True)  # within deadband
    assert tracker.get_target() == 0.0
```

- [ ] **Step 6: Test waist joint limits**

```python
def test_waist_limits():
    tracker = WaistTracker(limit=1.0)
    tracker.update(2.0, 1.0, True)
    assert tracker.get_target() == 1.0  # clamped
```

- [ ] **Step 7: Test maximum angular speed**

```python
def test_waist_max_speed():
    # Large twist change over short time should be rate-limited
```

- [ ] **Step 8: Test tracking loss holds last target**

```python
def test_waist_hold_on_loss():
    tracker = WaistTracker()
    tracker.update(0.5, 1.0, True)
    tracker.update(0.0, 1.6, False)  # >0.5s timeout
    assert tracker.get_target() == 0.5
```

- [ ] **Step 9: Test smooth recovery after resume**

```python
def test_waist_smooth_recovery():
    # After loss, resume should ramp smoothly
```

- [ ] **Step 10: Test arm angles unchanged when torso rotates but arms fixed to torso**

```python
def test_no_double_rotation():
    # Torso rotates +0.5 rad, arms fixed relative to torso
    # Arm joint angles should not include the torso rotation
```

- [ ] **Step 11: Test no double rotation in full pipeline**

```python
def test_full_pipeline_no_double_rotation():
    # map_pose_to_joints with waist_yaw should compensate
```

- [ ] **Step 12: Test old CSV compatibility**

```python
def test_waist_old_csv_compatibility():
    # Part 1 CSV without waist columns -> replay works, waist stays neutral
```

- [ ] **Step 13: Test new waist CSV recording and replay**

```python
def test_waist_csv_record_replay():
    # Record with waist data -> replay verifies waist targets
```

- [ ] **Step 14: Test invalid landmarks and NaN/Inf protection**

```python
def test_waist_invalid_landmarks():
    # Missing shoulders/hips -> returns None, no NaN to controller
```

---

### Task 10: Visual Verification (Manual)

**Files:**
- None (manual test)

**Interfaces:**
- Consumes: Built system
- Produces: Manual verification results

- [ ] **Step 1: Launch webcam + MuJoCo viewer**

Run: `python scripts/pose_to_mujoco.py`

- [ ] **Step 2: Test stand straight -> waist neutral**

- [ ] **Step 3: Test rotate torso left -> robot waist rotates left**

- [ ] **Step 4: Test rotate torso right -> robot waist rotates right**

- [ ] **Step 5: Test arms fixed to torso while twisting -> no double rotation**

- [ ] **Step 6: Test hide shoulders/hips -> waist holds position**

- [ ] **Step 7: Test restore visibility -> smooth recovery**

- [ ] **Step 8: Test bilateral arms + both grippers still work**

- [ ] **Step 9: Test CSV recording -> replay verifies waist data**

- [ ] **Step 10: Test 'W' key calibration capture**

---

### Task 11: Run All Tests and Verify

**Files:**
- None

**Interfaces:**
- Consumes: All test files
- Produces: Pass/fail results

- [ ] **Step 1: Run existing Stage 1 and Stage 2 tests**

```bash
python scripts/test_pose_mapping.py
```

- [ ] **Step 2: Run new waist tests (they're in the same file)**

- [ ] **Step 3: Fix any failures**

- [ ] **Step 4: Verify no regressions in bilateral/hand tests**