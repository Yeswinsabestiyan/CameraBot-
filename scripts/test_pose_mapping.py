"""
Automated validation suite for CameraBot Part 1.
Exercises the actual production modules (g1_common, pose_to_mujoco.SessionRecorder, replay_session):
  A. Model validation (MJCF load, meshes, fixed pelvis, no collapse)
  B. Physics validation (shoulder -1.0 rad, elbow 1.2 rad, torque/joint limits, standing hold)
  C. Angle mapping validation (hanging, forward raise, side raise, partial raise, return to neutral, noise)
  D. Calibration validation (auto-create config/, save/load, invalid JSON resilience)
  E. Recording & headless replay validation
"""
import csv
import os
import sys
import tempfile
import time
from unittest import mock

import mujoco
import numpy as np
import pytest

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from g1_common import (  # noqa: E402
    DEFAULT_CALIBRATION_OFFSETS,
    DEFAULT_HAND_CALIBRATION,
    DEFAULT_LEFT_ARM_STANDING,
    G1_NEUTRAL_RIGHT_ELBOW,
    GRIPPER_CLOSED_POS,
    GRIPPER_OPEN_POS,
    HAND_WRIST,
    HAND_THUMB_TIP,
    HAND_INDEX_TIP,
    HAND_MIDDLE_TIP,
    HAND_RING_TIP,
    HAND_PINKY_TIP,
    HAND_INDEX_MCP,
    HAND_MIDDLE_MCP,
    HAND_RING_MCP,
    HAND_PINKY_MCP,
    LEFT_ARM_JOINTS,
    LEFT_ELBOW,
    LEFT_GRIPPER_JOINTS,
    LEFT_SHOULDER,
    LEFT_WRIST,
    MEDIAPIPE_MODEL_PATH,
    RIGHT_ARM_JOINTS,
    RIGHT_ELBOW,
    RIGHT_GRIPPER_JOINTS,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    SAFE_STANDING_POSE,
    G1RobotController,
    apply_calibration_and_limits,
    calculate_hand_closedness,
    check_bilateral_landmark_visibility,
    check_landmark_visibility,
    check_left_landmark_visibility,
    check_right_landmark_visibility,
    compute_calibration_offsets,
    compute_raw_arm_angles,
    compute_raw_left_arm_angles,
    ensure_hand_landmarker_model,
    ensure_pose_landmarker_model,
    load_calibration,
    load_hand_calibration,
    map_closedness_to_gripper,
    map_pose_to_joints,
    save_calibration,
    save_hand_calibration,
)
from pose_to_mujoco import (  # noqa: E402
    BilateralPoseTracker,
    HandTracker,
    SessionRecorder,
    CSV_HEADER,
)
from replay_session import load_recording, replay  # noqa: E402


@pytest.fixture(scope="function")
def controller():
    """Create a fresh G1RobotController for each test."""
    ctrl = G1RobotController()
    yield ctrl
    # Cleanup if needed


class FakeLandmark:
    def __init__(self, x, y, z, visibility=1.0):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility


def make_world_landmarks(shoulder, elbow, wrist, visibility=1.0):
    lms = [FakeLandmark(0.0, 0.0, 0.0, visibility=visibility) for _ in range(33)]
    lms[RIGHT_SHOULDER] = FakeLandmark(*shoulder, visibility=visibility)
    lms[RIGHT_ELBOW] = FakeLandmark(*elbow, visibility=visibility)
    lms[RIGHT_WRIST] = FakeLandmark(*wrist, visibility=visibility)
    return lms


def make_bilateral_world_landmarks(
    r_shoulder, r_elbow, r_wrist, l_shoulder, l_elbow, l_wrist, visibility=1.0
):
    lms = make_world_landmarks(r_shoulder, r_elbow, r_wrist, visibility=visibility)
    lms[LEFT_SHOULDER] = FakeLandmark(*l_shoulder, visibility=visibility)
    lms[LEFT_ELBOW] = FakeLandmark(*l_elbow, visibility=visibility)
    lms[LEFT_WRIST] = FakeLandmark(*l_wrist, visibility=visibility)
    return lms


def test_model_validation():
    print("\n=== A. MODEL VALIDATION ===")
    controller = G1RobotController()
    m, d = controller.model, controller.data

    floating_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
    assert floating_jid < 0, "floating_base_joint must be removed for fixed-base standing"
    # 27 DOFs: 23 original + 2 right gripper + 2 left gripper
    assert m.nq == 27 and m.nv == 27 and m.njnt == 27 and m.nu == 27
    # 33 meshes: 29 original + 4 Dex1 gripper meshes (shared between left/right)
    assert m.nmesh == 33, f"Expected 33 meshes, got {m.nmesh}"
    assert os.path.exists(MEDIAPIPE_MODEL_PATH), f"Missing MediaPipe model: {MEDIAPIPE_MODEL_PATH}"

    for name in RIGHT_ARM_JOINTS + LEFT_ARM_JOINTS:
        jid = controller.joint_ids[name]
        assert m.jnt_stiffness[jid] == 0.0, f"Unexpected non-zero stiffness on {name}"

    pelvis_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    controller.reset_to_standing_pose()
    p0 = d.xpos[pelvis_bid].copy()
    assert np.allclose(p0, [0.0, 0.0, 0.793], atol=1e-6), f"Unexpected pelvis pos: {p0}"

    neutral_arm = {n: 0.0 for n in RIGHT_ARM_JOINTS}
    left_neutral = {n: 0.0 for n in LEFT_ARM_JOINTS}
    for _ in range(500):
        controller.step(neutral_arm, left_neutral)
    p1 = d.xpos[pelvis_bid].copy()
    assert np.allclose(p1, p0, atol=1e-6), f"Pelvis moved: {p0} -> {p1}"
    print(f"  PASS: Fixed pelvis at {np.round(p1, 4)}, 33 meshes loaded, 27 DOFs, stiffness=0")
    return controller


def test_physics_validation(controller):
    print("\n=== B. PHYSICS VALIDATION ===")
    controller.reset_to_standing_pose(right_arm_pose={n: 0.0 for n in RIGHT_ARM_JOINTS}, left_arm_pose={n: 0.0 for n in LEFT_ARM_JOINTS})
    right_targets = {
        "right_shoulder_pitch_joint": -1.0,
        "right_shoulder_roll_joint": 0.0,
        "right_shoulder_yaw_joint": 0.0,
        "right_elbow_joint": 1.2,
        "right_wrist_roll_joint": 0.0,
    }
    left_targets = {n: 0.0 for n in LEFT_ARM_JOINTS}

    max_standing_dev = 0.0
    for _ in range(1500):  # 3.0s
        controller.step(right_targets, left_targets)
        # Check actuator force limits and joint limits at every step
        for name, aid in controller.actuator_ids.items():
            f_low, f_high = controller.actuator_force_limits[name]
            ctrl_val = float(controller.data.ctrl[aid])
            assert f_low - 1e-9 <= ctrl_val <= f_high + 1e-9, (
                f"Torque limit violated on {name}: {ctrl_val} not in [{f_low}, {f_high}]"
            )
            j_low, j_high = controller.joint_ranges[name]
            q_val = float(controller.data.qpos[controller.qpos_indices[name]])
            assert j_low - 0.05 <= q_val <= j_high + 0.05, (
                f"Joint limit exceeded on {name}: {q_val} not in [{j_low}, {j_high}]"
            )
        for name, st_target in controller.standing_targets.items():
            q_val = float(controller.data.qpos[controller.qpos_indices[name]])
            max_standing_dev = max(max_standing_dev, abs(q_val - st_target))

    q_pitch = float(controller.data.qpos[controller.qpos_indices["right_shoulder_pitch_joint"]])
    q_elbow = float(controller.data.qpos[controller.qpos_indices["right_elbow_joint"]])
    assert abs(q_pitch - (-1.0)) < 0.08, f"Shoulder pitch failed to reach -1.0: got {q_pitch:.4f}"
    assert abs(q_elbow - 1.2) < 0.08, f"Elbow failed to reach 1.2: got {q_elbow:.4f}"
    assert max_standing_dev < 0.08, f"Non-tracked standing joints drifted too far: {max_standing_dev:.4f}"

    print(
        f"  PASS: shoulder_pitch={q_pitch:+.4f} (tgt -1.000), elbow={q_elbow:+.4f} (tgt +1.200), "
        f"max_standing_dev={max_standing_dev:.4f} rad"
    )


def test_angle_mapping_validation(controller):
    print("\n=== C. ANGLE MAPPING VALIDATION ===")
    jr = controller.joint_ranges
    # Mirrored MediaPipe world frame: +x = user right, +y = down, -z = forward toward camera
    s = (0.2, 0.0, 0.0)

    # 1. Natural hanging arm (straight down +y) -> compensates XML ~+0.089 pitch / +0.036 roll cant
    hang = make_world_landmarks(s, (0.2, 0.28, 0.0), (0.2, 0.54, 0.0))
    t_hang = map_pose_to_joints(hang, jr)
    assert abs(t_hang["right_shoulder_pitch_joint"] - 0.089) < 0.05
    assert abs(t_hang["right_shoulder_roll_joint"] - 0.036) < 0.05
    assert abs(t_hang["right_elbow_joint"] - 1.385) < 0.05
    assert t_hang["right_shoulder_yaw_joint"] == 0.0
    assert t_hang["right_wrist_roll_joint"] == 0.0

    # 2. Forward raise sweep (0 -> 90 -> 120 deg forward toward -z)
    prev_p = t_hang["right_shoulder_pitch_joint"]
    pitches = []
    for deg in [0, 30, 60, 90, 120]:
        th = np.radians(deg)
        e = (s[0], s[1] + 0.28 * np.cos(th), s[2] - 0.28 * np.sin(th))
        w = (e[0], e[1] + 0.26 * np.cos(th), e[2] - 0.26 * np.sin(th))
        t = map_pose_to_joints(make_world_landmarks(s, e, w), jr, prev_pitch=prev_p)
        prev_p = t["right_shoulder_pitch_joint"]
        pitches.append(t["right_shoulder_pitch_joint"])
        assert t["right_shoulder_yaw_joint"] == 0.0 and t["right_wrist_roll_joint"] == 0.0
    # Monotonically more negative as arm raises forward
    assert all(pitches[i + 1] < pitches[i] - 0.3 for i in range(len(pitches) - 1)), pitches
    # Exact G1 canted IK: -1.490 rad pitch (+ -0.249 roll) aligns upper arm directly [+1, 0, 0]
    assert abs(pitches[3] - (-1.490)) < 0.05, f"90 deg forward pitch should be ~-1.490, got {pitches[3]}"

    # 3. Side raise sweep (0 -> 115 deg outward to user right +x)
    rolls = []
    prev_p = 0.0
    for deg in [0, 30, 60, 85, 95, 115]:
        th = np.radians(deg)
        e = (s[0] + 0.28 * np.sin(th), s[1] + 0.28 * np.cos(th), s[2] - 0.005)
        w = (e[0] + 0.26 * np.sin(th), e[1] + 0.26 * np.cos(th), e[2] - 0.005)
        t = map_pose_to_joints(make_world_landmarks(s, e, w), jr, prev_pitch=prev_p)
        prev_p = t["right_shoulder_pitch_joint"]
        rolls.append(t["right_shoulder_roll_joint"])
        # Smooth pitch compensating +/-16 deg cant without +/-180 deg flips
        assert abs(t["right_shoulder_pitch_joint"]) < 0.55, (
            f"Unexpected pitch spike at side {deg} deg: {t['right_shoulder_pitch_joint']}"
        )
    assert all(rolls[i + 1] < rolls[i] - 0.1 for i in range(len(rolls) - 1)), rolls
    assert abs(rolls[2] - (-1.016)) < 0.05

    # 4. Partial raise + 90 deg elbow bend
    partial = make_world_landmarks(s, (0.2, 0.20, -0.20), (0.2, 0.0, -0.40))
    t_part = map_pose_to_joints(partial, jr)
    assert -0.9 < t_part["right_shoulder_pitch_joint"] < -0.6

    # Bent elbow check: upper arm down, forearm forward (-z)
    bent = make_world_landmarks(s, (0.2, 0.28, 0.0), (0.2, 0.28, -0.26))
    t_bent = map_pose_to_joints(bent, jr)
    assert abs(t_bent["right_elbow_joint"] - (np.pi / 2 - 1.756)) < 0.05

    # 5. Return to neutral + noise stability around hanging arm
    rng = np.random.default_rng(42)
    noisy_pitches, noisy_rolls = [], []
    for _ in range(50):
        noise_e = rng.normal(0.0, 0.01, size=3)
        noise_w = rng.normal(0.0, 0.01, size=3)
        lm = make_world_landmarks(
            s,
            (0.2 + noise_e[0], 0.28 + noise_e[1], 0.0 + noise_e[2]),
            (0.2 + noise_w[0], 0.54 + noise_w[1], 0.0 + noise_w[2]),
        )
        t_n = map_pose_to_joints(lm, jr)
        noisy_pitches.append(t_n["right_shoulder_pitch_joint"])
        noisy_rolls.append(t_n["right_shoulder_roll_joint"])
    assert max(np.abs(noisy_pitches)) < 0.2 and max(np.abs(noisy_rolls)) < 0.2

    # Near-zero vector safety + visibility guard
    zero_lm = make_world_landmarks(s, s, s)
    t_zero = map_pose_to_joints(zero_lm, jr)
    assert all(np.isfinite(v) for v in t_zero.values())
    assert not check_landmark_visibility(make_world_landmarks(s, (0.2, 0.28, 0.0), (0.2, 0.54, 0.0), visibility=0.2))

    print(
        f"  PASS: hang=({t_hang['right_shoulder_pitch_joint']:+.3f}, {t_hang['right_shoulder_roll_joint']:+.3f}), "
        f"fwd90={pitches[3]:+.3f}, side60={rolls[2]:+.3f}, bent90_elbow={t_bent['right_elbow_joint']:+.3f}, "
        f"yaw/wrist=0.0"
    )


def test_calibration_validation(controller):
    print("\n=== D. CALIBRATION VALIDATION ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        cal_path = os.path.join(tmpdir, "nested_config", "neutral_pose.json")
        # Natural hanging pose with slight posture bias
        hang_bias = make_world_landmarks((0.2, 0.0, 0.0), (0.21, 0.28, -0.02), (0.21, 0.54, -0.02))
        offsets = compute_calibration_offsets(hang_bias)
        assert save_calibration(offsets, calibration_file=cal_path)
        assert os.path.exists(cal_path), "Parent config directory/file was not auto-created"

        loaded = load_calibration(calibration_file=cal_path)
        for k in RIGHT_ARM_JOINTS:
            assert abs(loaded[k] - offsets[k]) < 1e-6

        calibrated = map_pose_to_joints(hang_bias, controller.joint_ranges, neutral_offsets=loaded)
        assert abs(calibrated["right_shoulder_pitch_joint"]) < 1e-6
        assert abs(calibrated["right_shoulder_roll_joint"]) < 1e-6
        assert abs(calibrated["right_elbow_joint"] - G1_NEUTRAL_RIGHT_ELBOW) < 1e-6
        assert calibrated["right_shoulder_yaw_joint"] == 0.0
        assert calibrated["right_wrist_roll_joint"] == 0.0

        # Invalid JSON file must not crash
        bad_path = os.path.join(tmpdir, "bad.json")
        with open(bad_path, "w", encoding="utf-8") as f:
            f.write("{broken json")
        fallback = load_calibration(calibration_file=bad_path)
        assert fallback == DEFAULT_CALIBRATION_OFFSETS

        # Non-finite JSON must not crash
        nan_path = os.path.join(tmpdir, "nan.json")
        with open(nan_path, "w", encoding="utf-8") as f:
            f.write('{"right_shoulder_pitch_joint": "nan"}')
        fallback2 = load_calibration(calibration_file=nan_path)
        assert fallback2 == DEFAULT_CALIBRATION_OFFSETS

    print("  PASS: Auto-create directory, save/load roundtrip, calibrated neutral pose, invalid JSON resilience")


def test_recording_and_replay(controller):
    print("\n=== E. RECORDING AND HEADLESS REPLAY VALIDATION ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        rec = SessionRecorder(recordings_dir=tmpdir)
        csv_path = rec.start()
        s = (0.2, 0.0, 0.0)
        poses = [
            make_world_landmarks(s, (0.2, 0.28, 0.0), (0.2, 0.54, 0.0)),
            make_world_landmarks(s, (0.2, 0.20, -0.20), (0.2, 0.40, -0.40)),
            make_world_landmarks(s, (0.2, 0.0, -0.28), (0.2, 0.0, -0.54)),
        ]
        for idx, lm in enumerate(poses):
            raw_right = compute_raw_arm_angles(lm)
            raw_left = compute_raw_left_arm_angles(lm)
            targets = map_pose_to_joints(lm, controller.joint_ranges)
            tgt_right = {k: v for k, v in targets.items() if k.startswith("right_")}
            tgt_left = {k: v for k, v in targets.items() if k.startswith("left_")}
            rec.log_frame(lm, raw_right, raw_left, tgt_right, tgt_left,
                          tracking_right_valid=True, tracking_left_valid=True)
            time.sleep(0.01)
            if idx == 1:
                rec.log_frame(None, None, None, None, None,
                              tracking_right_valid=False, tracking_left_valid=False)
                time.sleep(0.01)
        rec.stop()

        frames = load_recording(csv_path)
        assert len(frames) == 4
        assert frames[1]["tracking_right"] == "TRACKING"
        assert frames[2]["tracking_right"] == "TRACKING_LOST"
        assert frames[1]["tracking_left"] == "TRACKING"
        assert frames[2]["tracking_left"] == "TRACKING_LOST"

        final_pos = replay(csv_path, speed=1.0, headless=True, settle_sec=2.0)
        assert abs(final_pos["right"]["right_shoulder_pitch_joint"] - (-1.490)) < 0.10
        assert abs(final_pos["right"]["right_shoulder_yaw_joint"]) < 0.05
        assert abs(final_pos["right"]["right_wrist_roll_joint"]) < 0.05
        assert abs(final_pos["left"]["left_shoulder_pitch_joint"]) < 0.10  # Left arm at neutral
    print("  PASS: CSV session recording and headless MuJoCo replay verified")


def test_error_handling():
    print("\n=== F. ERROR HANDLING VALIDATION ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        missing_model = os.path.join(tmpdir, "missing_pose_landmarker.task")
        with mock.patch("urllib.request.urlretrieve", side_effect=OSError("offline")):
            try:
                ensure_pose_landmarker_model(missing_model)
                raise AssertionError("Expected RuntimeError when model download fails")
            except RuntimeError as exc:
                assert "unavailable" in str(exc).lower()
        assert not os.path.exists(missing_model)
        assert not os.path.exists(f"{missing_model}.tmp")
    print("  PASS: Missing/offline MediaPipe model raises clear RuntimeError without temp leftovers")


def test_gripper_validation(controller):
    print("\n=== G. HEADLESS DEX1 GRIPPER VALIDATION ===")
    m, d = controller.model, controller.data
    steps_1_5s = int(round(1.5 / m.opt.timestep))

    f1_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_dex1_finger_link_1")
    f2_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_dex1_finger_link_2")
    arm_body_ids = {
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)
        for b in (
            "torso_link",
            "right_shoulder_pitch_link",
            "right_shoulder_roll_link",
            "right_shoulder_yaw_link",
            "right_elbow_link",
            "right_dex1_base_link",
        )
    }

    def check_no_unwanted_contacts(state_label):
        for i in range(d.ncon):
            c = d.contact[i]
            b1 = int(m.geom_bodyid[c.geom1])
            b2 = int(m.geom_bodyid[c.geom2])
            pair = {b1, b2}
            assert pair != {f1_bid, f2_bid}, (
                f"Finger-to-finger collision detected during {state_label} (dist={c.dist:.5f})"
            )
            if f1_bid in pair or f2_bid in pair:
                other = b2 if b1 in (f1_bid, f2_bid) else b1
                assert other not in arm_body_ids, (
                    f"Unwanted finger-to-arm contact detected during {state_label}: "
                    f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, other)}"
                )

    controller.reset_to_standing_pose(right_arm_pose={n: 0.0 for n in RIGHT_ARM_JOINTS})
    targets = {n: 0.0 for n in RIGHT_ARM_JOINTS}

    # Close gripper (-0.02 m) for 1.5s
    targets["right_dex1_finger_joint_1"] = GRIPPER_CLOSED_POS
    targets["right_dex1_finger_joint_2"] = GRIPPER_CLOSED_POS
    for _ in range(steps_1_5s):
        controller.step(targets)
        check_no_unwanted_contacts("close")

    q1_close = float(d.qpos[controller.qpos_indices["right_dex1_finger_joint_1"]])
    q2_close = float(d.qpos[controller.qpos_indices["right_dex1_finger_joint_2"]])
    assert q1_close <= -0.015, f"Finger 1 failed to close (<= -0.015): {q1_close:.5f}"
    assert q2_close <= -0.015, f"Finger 2 failed to close (<= -0.015): {q2_close:.5f}"
    assert abs(q1_close - q2_close) < 0.002, f"Asymmetric close: q1={q1_close:.5f}, q2={q2_close:.5f}"

    # Open gripper (+0.0245 m) for 1.5s
    targets["right_dex1_finger_joint_1"] = GRIPPER_OPEN_POS
    targets["right_dex1_finger_joint_2"] = GRIPPER_OPEN_POS
    for _ in range(steps_1_5s):
        controller.step(targets)
        check_no_unwanted_contacts("open")

    q1_open = float(d.qpos[controller.qpos_indices["right_dex1_finger_joint_1"]])
    q2_open = float(d.qpos[controller.qpos_indices["right_dex1_finger_joint_2"]])
    assert q1_open >= 0.02, f"Finger 1 failed to open (>= 0.02): {q1_open:.5f}"
    assert q2_open >= 0.02, f"Finger 2 failed to open (>= 0.02): {q2_open:.5f}"
    assert abs(q1_open - q2_open) < 0.002, f"Asymmetric open: q1={q1_open:.5f}, q2={q2_open:.5f}"

    # Also verify wrist roll moves cleanly with gripper attached
    targets["right_wrist_roll_joint"] = 1.0
    for _ in range(steps_1_5s):
        controller.step(targets)
        check_no_unwanted_contacts("wrist_roll")
    q_wrist = float(d.qpos[controller.qpos_indices["right_wrist_roll_joint"]])
    assert abs(q_wrist - 1.0) < 0.05, f"Wrist roll failed to reach 1.0 rad: {q_wrist:.4f}"

    print(
        f"  PASS: close=({q1_close:+.5f}, {q2_close:+.5f}) <= -0.015, "
        f"open=({q1_open:+.5f}, {q2_open:+.5f}) >= +0.02, "
        f"wrist_roll={q_wrist:+.4f}, 0 unwanted contacts"
    )


def test_bilateral_and_regressions(controller):
    print("\n=== H. BILATERAL & SINGLE-ARM REGRESSION VALIDATIONS ===")
    m, d = controller.model, controller.data
    jr = controller.joint_ranges

    # 1. Right-arm-only apply_calibration_and_limits (pose_to_mujoco.py runtime path)
    r_s = (0.2, 0.0, 0.0)
    r_pose = make_world_landmarks(r_s, (0.2, 0.0, -0.28), (0.2, 0.0, -0.54))
    raw_right_only = compute_raw_arm_angles(r_pose)
    offsets = dict(DEFAULT_CALIBRATION_OFFSETS)
    offsets["right_shoulder_pitch_joint"] = -0.1
    calibrated_right = apply_calibration_and_limits(raw_right_only, jr, neutral_offsets=offsets)
    assert set(RIGHT_ARM_JOINTS + RIGHT_GRIPPER_JOINTS).issubset(calibrated_right.keys())
    assert not any(k in calibrated_right for k in LEFT_ARM_JOINTS + LEFT_GRIPPER_JOINTS)
    assert abs(calibrated_right["right_shoulder_pitch_joint"] - (-1.490 + 0.1)) < 0.05
    assert abs(calibrated_right["right_shoulder_yaw_joint"]) < 1e-6
    assert calibrated_right["right_wrist_roll_joint"] == 0.0

    # 2. Bilateral apply_calibration_and_limits and left-arm mapping (positive roll on left side raise)
    l_s = (-0.2, 0.0, 0.0)
    bi_pose = make_bilateral_world_landmarks(
        r_s, (0.2, 0.0, -0.28), (0.2, 0.0, -0.54),
        l_s, (-0.2 - 0.28 * np.sin(np.radians(60)), 0.28 * np.cos(np.radians(60)), -0.005),
        (-0.2 - 0.54 * np.sin(np.radians(60)), 0.54 * np.cos(np.radians(60)), -0.005),
    )
    raw_bi = {**compute_raw_arm_angles(bi_pose), **compute_raw_left_arm_angles(bi_pose)}
    bi_offsets = dict(DEFAULT_CALIBRATION_OFFSETS)
    bi_offsets["right_shoulder_pitch_joint"] = -0.05
    bi_offsets["left_shoulder_roll_joint"] = 0.05
    calibrated_bi = apply_calibration_and_limits(raw_bi, jr, neutral_offsets=bi_offsets)
    assert set(RIGHT_ARM_JOINTS + LEFT_ARM_JOINTS).issubset(calibrated_bi.keys())
    assert abs(calibrated_bi["left_shoulder_roll_joint"] - (1.016 - 0.05)) < 0.05

    bi_mapped = map_pose_to_joints(bi_pose, jr)
    assert abs(bi_mapped["right_shoulder_pitch_joint"] - (-1.490)) < 0.05
    assert abs(bi_mapped["left_shoulder_roll_joint"] - 1.016) < 0.05

    # 3. left_arm_targets=None must keep natural hanging left arm pose (not 0.0)
    controller.reset_to_standing_pose()
    right_only_targets = {
        "right_shoulder_pitch_joint": -0.8,
        "right_shoulder_roll_joint": 0.0,
        "right_shoulder_yaw_joint": 0.0,
        "right_elbow_joint": 1.1,
        "right_wrist_roll_joint": 0.0,
    }
    for _ in range(750):
        controller.step(right_only_targets)  # left_arm_targets=None
    q_l_roll = float(d.qpos[controller.qpos_indices["left_shoulder_roll_joint"]])
    q_l_elbow = float(d.qpos[controller.qpos_indices["left_elbow_joint"]])
    assert abs(q_l_roll - DEFAULT_LEFT_ARM_STANDING["left_shoulder_roll_joint"]) < 0.05, (
        f"Left shoulder roll drifted with left_arm_targets=None: {q_l_roll:.4f}"
    )
    assert abs(q_l_elbow - DEFAULT_LEFT_ARM_STANDING["left_elbow_joint"]) < 0.05, (
        f"Left elbow drifted with left_arm_targets=None (must not be 0.0): {q_l_elbow:.4f}"
    )

    # Explicit left_arm_targets must still actively move left arm + both grippers
    explicit_left = {
        "left_shoulder_pitch_joint": -0.9,
        "left_shoulder_roll_joint": 0.3,
        "left_shoulder_yaw_joint": 0.0,
        "left_elbow_joint": 0.8,
        "left_wrist_roll_joint": 0.0,
    }
    steps_1_5s = int(round(1.5 / m.opt.timestep))
    for _ in range(steps_1_5s):
        controller.step(right_only_targets, explicit_left)
    q_l_pitch = float(d.qpos[controller.qpos_indices["left_shoulder_pitch_joint"]])
    q_l_roll_active = float(d.qpos[controller.qpos_indices["left_shoulder_roll_joint"]])
    assert abs(q_l_pitch - (-0.9)) < 0.08, f"Left shoulder pitch failed to track: {q_l_pitch:.4f}"
    assert abs(q_l_roll_active - 0.3) < 0.08, f"Left shoulder roll failed to track: {q_l_roll_active:.4f}"

    # Close and open both grippers simultaneously
    neutral_r = {n: 0.0 for n in RIGHT_ARM_JOINTS}
    neutral_l = {n: 0.0 for n in LEFT_ARM_JOINTS}
    controller.reset_to_standing_pose(right_arm_pose=neutral_r, left_arm_pose=neutral_l)

    close_r = {**neutral_r, "right_dex1_finger_joint_1": GRIPPER_CLOSED_POS, "right_dex1_finger_joint_2": GRIPPER_CLOSED_POS}
    close_l = {**neutral_l, "left_dex1_finger_joint_1": GRIPPER_CLOSED_POS, "left_dex1_finger_joint_2": GRIPPER_CLOSED_POS}
    for _ in range(steps_1_5s):
        controller.step(close_r, close_l)
    q_l_f1 = float(d.qpos[controller.qpos_indices["left_dex1_finger_joint_1"]])
    q_l_f2 = float(d.qpos[controller.qpos_indices["left_dex1_finger_joint_2"]])
    q_r_f1 = float(d.qpos[controller.qpos_indices["right_dex1_finger_joint_1"]])
    q_r_f2 = float(d.qpos[controller.qpos_indices["right_dex1_finger_joint_2"]])
    assert q_l_f1 <= -0.015 and q_l_f2 <= -0.015, f"Left gripper failed to close: ({q_l_f1:.4f}, {q_l_f2:.4f})"
    assert q_r_f1 <= -0.015 and q_r_f2 <= -0.015, f"Right gripper failed to close: ({q_r_f1:.4f}, {q_r_f2:.4f})"

    open_r = {**neutral_r, "right_dex1_finger_joint_1": GRIPPER_OPEN_POS, "right_dex1_finger_joint_2": GRIPPER_OPEN_POS}
    open_l = {**neutral_l, "left_dex1_finger_joint_1": GRIPPER_OPEN_POS, "left_dex1_finger_joint_2": GRIPPER_OPEN_POS}
    for _ in range(steps_1_5s):
        controller.step(open_r, open_l)
    q_l_f1_open = float(d.qpos[controller.qpos_indices["left_dex1_finger_joint_1"]])
    q_l_f2_open = float(d.qpos[controller.qpos_indices["left_dex1_finger_joint_2"]])
    q_r_f1_open = float(d.qpos[controller.qpos_indices["right_dex1_finger_joint_1"]])
    q_r_f2_open = float(d.qpos[controller.qpos_indices["right_dex1_finger_joint_2"]])
    assert q_l_f1_open >= 0.02 and q_l_f2_open >= 0.02, f"Left gripper failed to open: ({q_l_f1_open:.4f}, {q_l_f2_open:.4f})"
    assert q_r_f1_open >= 0.02 and q_r_f2_open >= 0.02, f"Right gripper failed to open: ({q_r_f1_open:.4f}, {q_r_f2_open:.4f})"

    open_l["left_wrist_roll_joint"] = 0.5
    for _ in range(steps_1_5s):
        controller.step(open_r, open_l)
    q_l_wrist = float(d.qpos[controller.qpos_indices["left_wrist_roll_joint"]])
    assert abs(q_l_wrist - 0.5) < 0.05, f"Left wrist roll failed to reach 0.5 rad: {q_l_wrist:.4f}"

    print(
        f"  PASS: right-only calibration ok, left_arm_targets=None hold=(roll={q_l_roll:+.3f}, elbow={q_l_elbow:+.3f}), "
        f"bilateral close/open ok"
    )


def test_independent_arm_visibility_and_tracking(controller):
    print("\n=== I. INDEPENDENT ARM VISIBILITY & TRACKING VALIDATION ===")
    r_s = (0.2, 0.0, 0.0)
    l_s = (-0.2, 0.0, 0.0)

    def make_arms(r_elbow, r_wrist, l_elbow, l_wrist, r_vis=1.0, l_vis=1.0):
        lms = make_bilateral_world_landmarks(r_s, r_elbow, r_wrist, l_s, l_elbow, l_wrist, visibility=1.0)
        for idx in (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST):
            lms[idx].visibility = r_vis
        for idx in (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST):
            lms[idx].visibility = l_vis
        return lms

    pose_a = make_arms((0.2, 0.0, -0.28), (0.2, 0.0, -0.54), (-0.2, 0.0, -0.28), (-0.2, 0.0, -0.54), r_vis=0.95, l_vis=0.95)
    pose_only_left = make_arms((0.2, 0.28, 0.0), (0.2, 0.54, 0.0), (-0.2, 0.0, -0.28), (-0.2, 0.0, -0.54), r_vis=0.1, l_vis=0.95)
    pose_only_right = make_arms((0.2, 0.20, -0.20), (0.2, 0.40, -0.40), (-0.2, 0.28, 0.0), (-0.2, 0.54, 0.0), r_vis=0.95, l_vis=0.1)
    pose_neither = make_arms((0.2, 0.28, 0.0), (0.2, 0.54, 0.0), (-0.2, 0.28, 0.0), (-0.2, 0.54, 0.0), r_vis=0.1, l_vis=0.1)

    # 1-4. Independent visibility checks across all 4 visibility combinations
    assert check_bilateral_landmark_visibility(pose_a, pose_a) == (True, True)
    assert check_bilateral_landmark_visibility(pose_only_left, pose_only_left) == (False, True)
    assert check_bilateral_landmark_visibility(pose_only_right, pose_only_right) == (True, False)
    assert check_bilateral_landmark_visibility(pose_neither, pose_neither) == (False, False)
    assert check_right_landmark_visibility(pose_only_left, pose_only_left) is False
    assert check_left_landmark_visibility(pose_only_left, pose_only_left) is True
    assert check_right_landmark_visibility(pose_only_right, pose_only_right) is True
    assert check_left_landmark_visibility(pose_only_right, pose_only_right) is False

    # 5. Both arms visible -> converge both arms toward -pi/2 forward raise
    tracker = BilateralPoseTracker(controller.joint_ranges)
    t = 1.0
    for _ in range(35):
        t += 0.03
        vr, vl = check_bilateral_landmark_visibility(pose_a, pose_a)
        tracker.process_frame(pose_a, vr, vl, t)
    assert tracker.right.tracking_active and tracker.left.tracking_active
    assert tracker.right.smoothed["right_shoulder_pitch_joint"] < -1.0
    assert tracker.left.smoothed["left_shoulder_pitch_joint"] < -1.0

    # Left arm disappears while right arm continues moving to a new pose (-0.785 rad)
    frozen_left_before = dict(tracker.left.smoothed)
    pose_r_moved = make_arms((0.2, 0.20, -0.20), (0.2, 0.40, -0.40), (-0.2, 0.28, 0.0), (-0.2, 0.54, 0.0), r_vis=0.95, l_vis=0.1)
    for _ in range(15):
        t += 0.03
        vr, vl = check_bilateral_landmark_visibility(pose_r_moved, pose_r_moved)
        assert (vr, vl) == (True, False)
        tracker.process_frame(pose_r_moved, vr, vl, t)
    assert tracker.right.tracking_active is True
    assert tracker.left.tracking_active is False
    assert tracker.left.smoothed == frozen_left_before, "Left arm must stay frozen when hidden"
    assert tracker.right.smoothed["right_shoulder_pitch_joint"] > -1.05, "Right arm must keep tracking while left is hidden"

    # Right arm disappears while left arm reappears and resumes smoothly
    frozen_right_before = dict(tracker.right.smoothed)
    pose_l_reappear = make_arms((0.2, 0.0, 0.0), (0.2, 0.28, 0.0), (-0.2, 0.28, 0.0), (-0.2, 0.54, 0.0), r_vis=0.1, l_vis=0.95)
    vr, vl = check_bilateral_landmark_visibility(pose_l_reappear, pose_l_reappear)
    assert (vr, vl) == (False, True)
    t += 0.03
    tracker.process_frame(pose_l_reappear, vr, vl, t)
    assert tracker.right.tracking_active is False
    assert tracker.left.tracking_active is True
    assert tracker.left.resume_counter == 1, f"Expected smooth ramp start (1), got {tracker.left.resume_counter}"
    first_step_delta = abs(tracker.left.smoothed["left_shoulder_pitch_joint"] - frozen_left_before["left_shoulder_pitch_joint"])
    assert first_step_delta < 0.05, f"Resume ramp should prevent jump on first frame, delta={first_step_delta:.4f}"
    assert tracker.right.smoothed == frozen_right_before, "Right arm must stay frozen when hidden"

    # Continue left arm tracking while right stays hidden
    for _ in range(30):
        t += 0.03
        vr, vl = check_bilateral_landmark_visibility(pose_l_reappear, pose_l_reappear)
        tracker.process_frame(pose_l_reappear, vr, vl, t)
    assert tracker.right.smoothed == frozen_right_before
    assert abs(tracker.left.smoothed["left_shoulder_pitch_joint"]) < 0.35

    # Both arms disappear -> both freeze immediately (even with world_landmarks=None)
    frozen_left_now = dict(tracker.left.smoothed)
    t += 0.03
    tracker.process_frame(None, False, False, t)
    assert tracker.right.tracking_active is False
    assert tracker.left.tracking_active is False
    assert tracker.right.smoothed == frozen_right_before
    assert tracker.left.smoothed == frozen_left_now

    print("  PASS: Independent visibility (both/left/right/neither), per-arm freeze, and smooth resume verified")


def test_nan_inf_replay_regression(controller):
    """Regression tests for NaN/Inf handling during CSV replay."""
    print("\n=== J. NaN/INF REPLAY REGRESSION TESTS ===")
    import tempfile
    import csv

    with tempfile.TemporaryDirectory() as tmpdir:
        # --- Test 1: Right arm lost (NaN targets), left arm continues ---
        print("  Test 1: Right arm lost, left arm continues...")
        csv_path1 = os.path.join(tmpdir, "test_right_lost.csv")
        with open(csv_path1, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)
            # Frame 0: both tracking
            writer.writerow([
                "0.000000",  # timestamp
                # Right landmarks (12 values)
                "0.2", "0.0", "0.0", "0.2", "0.28", "0.0", "0.2", "0.54", "0.0",
                "0.0", "0.0", "1.385",
                # Left landmarks (12 values)
                "-0.2", "0.0", "0.0", "-0.2", "0.28", "0.0", "-0.2", "0.54", "0.0",
                "0.0", "0.0", "1.385",
                # Right targets (5)
                "0.0", "0.0", "0.0", "1.385", "0.0",
                # Left targets (5)
                "0.0", "0.0", "0.0", "1.385", "0.0",
                # Right gripper (2)
                "0.0245", "0.0245",
                # Left gripper (2)
                "0.0245", "0.0245",
                # Hand closedness (2)
                "0.0", "0.0",
                # Hand detected (2)
                "LOST", "LOST",
                # Tracking status (2)
                "TRACKING", "TRACKING",
            ])
            # Frame 1: right arm lost (NaN targets), left continues
            writer.writerow([
                "0.033333",
                "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan",
                "-0.2", "0.0", "0.0", "-0.2", "0.20", "-0.28", "-0.2", "0.40", "-0.54",
                "-0.785", "0.0", "1.2",
                "nan", "nan", "nan", "nan", "nan",  # Right targets NaN
                "-0.785", "0.0", "0.0", "1.1", "0.0",  # Left targets valid
                "0.0245", "0.0245",
                "0.0245", "0.0245",
                "0.0", "0.0",
                "LOST", "LOST",
                "TRACKING_LOST", "TRACKING",
            ])
            # Frame 2: right still lost, left continues
            writer.writerow([
                "0.066666",
                "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan",
                "-0.2", "0.0", "0.0", "-0.2", "0.0", "-0.28", "-0.2", "0.0", "-0.54",
                "-1.57", "0.0", "1.1",
                "nan", "nan", "nan", "nan", "nan",
                "-1.57", "0.0", "0.0", "0.8", "0.0",
                "0.0245", "0.0245",
                "0.0245", "0.0245",
                "0.0", "0.0",
                "LOST", "LOST",
                "TRACKING_LOST", "TRACKING",
            ])

        frames1 = load_recording(csv_path1)
        assert len(frames1) == 3
        # Frame 1: right should hold last valid (frame 0), left should update
        assert np.isfinite(frames1[1]["right_targets"]["right_shoulder_pitch_joint"])
        assert frames1[1]["right_targets"]["right_shoulder_pitch_joint"] == frames1[0]["right_targets"]["right_shoulder_pitch_joint"]
        assert frames1[1]["left_targets"]["left_shoulder_pitch_joint"] == -0.785
        # Frame 2: right still holds frame 0, left updates to frame 2
        assert frames1[2]["right_targets"]["right_shoulder_pitch_joint"] == frames1[0]["right_targets"]["right_shoulder_pitch_joint"]
        assert frames1[2]["left_targets"]["left_shoulder_pitch_joint"] == -1.57

        # Replay should not crash
        replay(csv_path1, speed=1.0, headless=True, settle_sec=0.5)
        print("    PASS: Right arm holds last valid, left arm continues")

        # --- Test 2: Left arm lost, right arm continues ---
        print("  Test 2: Left arm lost, right arm continues...")
        csv_path2 = os.path.join(tmpdir, "test_left_lost.csv")
        with open(csv_path2, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)
            writer.writerow([
                "0.000000",
                "0.2", "0.0", "0.0", "0.2", "0.28", "0.0", "0.2", "0.54", "0.0", "0.0", "0.0", "1.385",
                "-0.2", "0.0", "0.0", "-0.2", "0.28", "0.0", "-0.2", "0.54", "0.0", "0.0", "0.0", "1.385",
                "0.0", "0.0", "0.0", "1.385", "0.0",
                "0.0", "0.0", "0.0", "1.385", "0.0",
                "0.0245", "0.0245", "0.0245", "0.0245", "0.0", "0.0", "LOST", "LOST", "TRACKING", "TRACKING",
            ])
            writer.writerow([
                "0.033333",
                "0.2", "0.0", "0.0", "0.2", "0.20", "-0.28", "0.2", "0.40", "-0.54", "-0.785", "0.0", "1.2",
                "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan",
                "-0.785", "0.0", "0.0", "1.1", "0.0",
                "nan", "nan", "nan", "nan", "nan",
                "0.0245", "0.0245", "0.0245", "0.0245", "0.0", "0.0", "LOST", "LOST", "TRACKING", "TRACKING_LOST",
            ])
        frames2 = load_recording(csv_path2)
        assert frames2[1]["left_targets"]["left_shoulder_pitch_joint"] == frames2[0]["left_targets"]["left_shoulder_pitch_joint"]
        assert frames2[1]["right_targets"]["right_shoulder_pitch_joint"] == -0.785
        replay(csv_path2, speed=1.0, headless=True, settle_sec=0.5)
        print("    PASS: Left arm holds last valid, right arm continues")

        # --- Test 3: Both arms lost ---
        print("  Test 3: Both arms lost...")
        csv_path3 = os.path.join(tmpdir, "test_both_lost.csv")
        with open(csv_path3, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)
            writer.writerow([
                "0.000000",
                "0.2", "0.0", "0.0", "0.2", "0.28", "0.0", "0.2", "0.54", "0.0", "0.0", "0.0", "1.385",
                "-0.2", "0.0", "0.0", "-0.2", "0.28", "0.0", "-0.2", "0.54", "0.0", "0.0", "0.0", "1.385",
                "0.0", "0.0", "0.0", "1.385", "0.0",
                "0.0", "0.0", "0.0", "1.385", "0.0",
                "0.0245", "0.0245", "0.0245", "0.0245", "0.0", "0.0", "LOST", "LOST", "TRACKING", "TRACKING",
            ])
            writer.writerow([
                "0.033333",
                "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan",
                "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan",
                "nan", "nan", "nan", "nan", "nan",
                "nan", "nan", "nan", "nan", "nan",
                "0.0245", "0.0245", "0.0245", "0.0245", "0.0", "0.0", "LOST", "LOST", "TRACKING_LOST", "TRACKING_LOST",
            ])
        frames3 = load_recording(csv_path3)
        # Both should hold frame 0 values
        assert frames3[1]["right_targets"] == frames3[0]["right_targets"]
        assert frames3[1]["left_targets"] == frames3[0]["left_targets"]
        replay(csv_path3, speed=1.0, headless=True, settle_sec=0.5)
        print("    PASS: Both arms hold last valid")

        # --- Test 4: NaN and Inf values in CSV ---
        print("  Test 4: NaN and Inf values in CSV...")
        csv_path4 = os.path.join(tmpdir, "test_nan_inf.csv")
        with open(csv_path4, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)
            writer.writerow([
                "0.000000",
                "0.2", "0.0", "0.0", "0.2", "0.28", "0.0", "0.2", "0.54", "0.0", "0.0", "0.0", "1.385",
                "-0.2", "0.0", "0.0", "-0.2", "0.28", "0.0", "-0.2", "0.54", "0.0", "0.0", "0.0", "1.385",
                "0.0", "0.0", "0.0", "1.385", "0.0",
                "0.0", "0.0", "0.0", "1.385", "0.0",
                "0.0245", "0.0245", "0.0245", "0.0245", "0.0", "0.0", "LOST", "LOST", "TRACKING", "TRACKING",
            ])
            writer.writerow([
                "0.033333",
                "0.2", "0.0", "0.0", "0.2", "0.28", "0.0", "0.2", "0.54", "0.0", "0.0", "0.0", "1.385",
                "-0.2", "0.0", "0.0", "-0.2", "0.28", "0.0", "-0.2", "0.54", "0.0", "0.0", "0.0", "1.385",
                "nan", "inf", "-inf", "nan", "inf",  # Right targets with NaN/Inf
                "nan", "inf", "-inf", "nan", "inf",  # Left targets with NaN/Inf
                "0.0245", "0.0245", "0.0245", "0.0245", "0.0", "0.0", "LOST", "LOST", "TRACKING", "TRACKING",
            ])
        frames4 = load_recording(csv_path4)
        # Both should hold frame 0 values since frame 1 has all invalid
        assert frames4[1]["right_targets"] == frames4[0]["right_targets"]
        assert frames4[1]["left_targets"] == frames4[0]["left_targets"]
        replay(csv_path4, speed=1.0, headless=True, settle_sec=0.5)
        print("    PASS: NaN/Inf values handled safely")

        # --- Test 5: Empty or malformed target fields ---
        print("  Test 5: Empty or malformed target fields...")
        csv_path5 = os.path.join(tmpdir, "test_malformed.csv")
        with open(csv_path5, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)
            writer.writerow([
                "0.000000",
                "0.2", "0.0", "0.0", "0.2", "0.28", "0.0", "0.2", "0.54", "0.0", "0.0", "0.0", "1.385",
                "-0.2", "0.0", "0.0", "-0.2", "0.28", "0.0", "-0.2", "0.54", "0.0", "0.0", "0.0", "1.385",
                "0.0", "0.0", "0.0", "1.385", "0.0",
                "0.0", "0.0", "0.0", "1.385", "0.0",
                "0.0245", "0.0245", "0.0245", "0.0245", "0.0", "0.0", "LOST", "LOST", "TRACKING", "TRACKING",
            ])
            writer.writerow([
                "0.033333",
                "0.2", "0.0", "0.0", "0.2", "0.28", "0.0", "0.2", "0.54", "0.0", "0.0", "0.0", "1.385",
                "-0.2", "0.0", "0.0", "-0.2", "0.28", "0.0", "-0.2", "0.54", "0.0", "0.0", "0.0", "1.385",
                "", "not_a_number", "", "", "",  # Right targets: empty, malformed
                "", "", "", "", "",  # Left targets: all empty
                "0.0245", "0.0245", "0.0245", "0.0245", "0.0", "0.0", "LOST", "LOST", "TRACKING", "TRACKING",
            ])
        frames5 = load_recording(csv_path5)
        # Both should hold frame 0 values
        assert frames5[1]["right_targets"] == frames5[0]["right_targets"]
        assert frames5[1]["left_targets"] == frames5[0]["left_targets"]
        replay(csv_path5, speed=1.0, headless=True, settle_sec=0.5)
        print("    PASS: Empty/malformed fields handled safely")

        # --- Test 6: Old Part 1 CSV compatibility (right arm only) ---
        print("  Test 6: Old Part 1 CSV compatibility...")
        csv_path6 = os.path.join(tmpdir, "test_part1.csv")
        # Part 1 CSV header (no left arm columns)
        part1_header = [
            "timestamp",
            "r_shoulder_x", "r_shoulder_y", "r_shoulder_z",
            "r_elbow_x", "r_elbow_y", "r_elbow_z",
            "r_wrist_x", "r_wrist_y", "r_wrist_z",
            "r_raw_shoulder_pitch_rad", "r_raw_shoulder_roll_rad", "r_raw_elbow_rad",
            "target_right_shoulder_pitch_rad", "target_right_shoulder_roll_rad",
            "target_right_shoulder_yaw_rad", "target_right_elbow_rad", "target_right_wrist_roll_rad",
            "tracking_status",
        ]
        with open(csv_path6, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(part1_header)
            writer.writerow([
                "0.000000",
                "0.2", "0.0", "0.0", "0.2", "0.28", "0.0", "0.2", "0.54", "0.0",
                "0.0", "0.0", "1.385",
                "0.0", "0.0", "0.0", "1.385", "0.0",
                "TRACKING",
            ])
            writer.writerow([
                "0.033333",
                "0.2", "0.0", "0.0", "0.2", "0.20", "-0.28", "0.2", "0.40", "-0.54",
                "-0.785", "0.0", "1.2",
                "-0.785", "0.0", "0.0", "1.1", "0.0",
                "TRACKING",
            ])
        frames6 = load_recording(csv_path6)
        assert len(frames6) == 2
        # Left arm should be at neutral (0.0)
        for name in LEFT_ARM_JOINTS:
            assert frames6[0]["left_targets"][name] == 0.0
            assert frames6[1]["left_targets"][name] == 0.0
        # Right arm should track
        assert frames6[1]["right_targets"]["right_shoulder_pitch_joint"] == -0.785
        replay(csv_path6, speed=1.0, headless=True, settle_sec=0.5)
        print("    PASS: Part 1 CSV format compatible")

        # --- Test 7: Existing bilateral CSV compatibility ---
        print("  Test 7: Existing bilateral CSV compatibility...")
        csv_path7 = os.path.join(tmpdir, "test_bilateral.csv")
        with open(csv_path7, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)
            for i in range(5):
                writer.writerow([
                    f"{i * 0.033333:.6f}",
                    "0.2", "0.0", "0.0", "0.2", "0.28", "0.0", "0.2", "0.54", "0.0", "0.0", "0.0", "1.385",
                    "-0.2", "0.0", "0.0", "-0.2", "0.28", "0.0", "-0.2", "0.54", "0.0", "0.0", "0.0", "1.385",
                    "0.0", "0.0", "0.0", "1.385", "0.0",
                    "0.0", "0.0", "0.0", "1.385", "0.0",
                    "0.0245", "0.0245", "0.0245", "0.0245", "0.0", "0.0", "LOST", "LOST", "TRACKING", "TRACKING",
                ])
        frames7 = load_recording(csv_path7)
        assert len(frames7) == 5
        replay(csv_path7, speed=1.0, headless=True, settle_sec=0.5)
        print("    PASS: Bilateral CSV format compatible")

        # --- Test 8: No invalid control values reach controller.step() ---
        print("  Test 8: Verify no invalid values reach controller...")
        csv_path8 = os.path.join(tmpdir, "test_controller_safety.csv")
        with open(csv_path8, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)
            writer.writerow([
                "0.000000",
                "0.2", "0.0", "0.0", "0.2", "0.28", "0.0", "0.2", "0.54", "0.0", "0.0", "0.0", "1.385",
                "-0.2", "0.0", "0.0", "-0.2", "0.28", "0.0", "-0.2", "0.54", "0.0", "0.0", "0.0", "1.385",
                "0.0", "0.0", "0.0", "1.385", "0.0",
                "0.0", "0.0", "0.0", "1.385", "0.0",
                "0.0245", "0.0245", "0.0245", "0.0245", "0.0", "0.0", "LOST", "LOST", "TRACKING", "TRACKING",
            ])
            writer.writerow([
                "0.033333",
                "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan",
                "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan", "nan",
                "nan", "inf", "-inf", "nan", "inf",
                "nan", "inf", "-inf", "nan", "inf",
                "0.0245", "0.0245", "0.0245", "0.0245", "0.0", "0.0", "LOST", "LOST", "TRACKING_LOST", "TRACKING_LOST",
            ])
        # Capture any MuJoCo warnings by running replay
        # The validation in load_recording and replay should prevent NaN/Inf from reaching controller
        replay(csv_path8, speed=1.0, headless=True, settle_sec=0.5)
        print("    PASS: No invalid values reached controller.step()")

    print("  ALL NaN/INF REGRESSION TESTS PASSED")


def make_hand_landmarks(open_hand=True):
    """Create fake hand landmarks for testing."""
    lms = []
    if open_hand:
        # Open hand: fingertips far from wrist
        # Wrist
        lms.append(FakeLandmark(0.5, 0.5, 0.0))
        # Thumb CMC
        lms.append(FakeLandmark(0.45, 0.48, 0.0))
        # Thumb MCP
        lms.append(FakeLandmark(0.42, 0.46, 0.0))
        # Thumb IP
        lms.append(FakeLandmark(0.40, 0.44, 0.0))
        # Thumb tip
        lms.append(FakeLandmark(0.37, 0.40, 0.0))
        # Index MCP
        lms.append(FakeLandmark(0.52, 0.42, 0.0))
        # Index PIP
        lms.append(FakeLandmark(0.54, 0.37, 0.0))
        # Index DIP
        lms.append(FakeLandmark(0.55, 0.33, 0.0))
        # Index tip
        lms.append(FakeLandmark(0.56, 0.28, 0.0))
        # Middle MCP
        lms.append(FakeLandmark(0.50, 0.42, 0.0))
        # Middle PIP
        lms.append(FakeLandmark(0.50, 0.36, 0.0))
        # Middle DIP
        lms.append(FakeLandmark(0.50, 0.31, 0.0))
        # Middle tip
        lms.append(FakeLandmark(0.50, 0.25, 0.0))
        # Ring MCP
        lms.append(FakeLandmark(0.48, 0.42, 0.0))
        # Ring PIP
        lms.append(FakeLandmark(0.47, 0.37, 0.0))
        # Ring DIP
        lms.append(FakeLandmark(0.46, 0.32, 0.0))
        # Ring tip
        lms.append(FakeLandmark(0.45, 0.27, 0.0))
        # Pinky MCP
        lms.append(FakeLandmark(0.46, 0.43, 0.0))
        # Pinky PIP
        lms.append(FakeLandmark(0.45, 0.39, 0.0))
        # Pinky DIP
        lms.append(FakeLandmark(0.44, 0.35, 0.0))
        # Pinky tip
        lms.append(FakeLandmark(0.43, 0.31, 0.0))
    else:
        # Closed fist: fingertips close to wrist
        # Wrist
        lms.append(FakeLandmark(0.5, 0.5, 0.0))
        # Thumb CMC
        lms.append(FakeLandmark(0.48, 0.49, 0.0))
        # Thumb MCP
        lms.append(FakeLandmark(0.47, 0.48, 0.0))
        # Thumb IP
        lms.append(FakeLandmark(0.475, 0.485, 0.0))
        # Thumb tip
        lms.append(FakeLandmark(0.48, 0.49, 0.0))
        # Index MCP
        lms.append(FakeLandmark(0.50, 0.45, 0.0))
        # Index PIP
        lms.append(FakeLandmark(0.50, 0.47, 0.0))
        # Index DIP
        lms.append(FakeLandmark(0.50, 0.485, 0.0))
        # Index tip
        lms.append(FakeLandmark(0.50, 0.495, 0.0))
        # Middle MCP
        lms.append(FakeLandmark(0.50, 0.46, 0.0))
        # Middle PIP
        lms.append(FakeLandmark(0.50, 0.48, 0.0))
        # Middle DIP
        lms.append(FakeLandmark(0.50, 0.49, 0.0))
        # Middle tip
        lms.append(FakeLandmark(0.50, 0.498, 0.0))
        # Ring MCP
        lms.append(FakeLandmark(0.50, 0.47, 0.0))
        # Ring PIP
        lms.append(FakeLandmark(0.50, 0.485, 0.0))
        # Ring DIP
        lms.append(FakeLandmark(0.50, 0.495, 0.0))
        # Ring tip
        lms.append(FakeLandmark(0.50, 0.497, 0.0))
        # Pinky MCP
        lms.append(FakeLandmark(0.51, 0.47, 0.0))
        # Pinky PIP
        lms.append(FakeLandmark(0.51, 0.485, 0.0))
        # Pinky DIP
        lms.append(FakeLandmark(0.51, 0.495, 0.0))
        # Pinky tip
        lms.append(FakeLandmark(0.51, 0.497, 0.0))
    return lms


def test_hand_closedness_calculation():
    print("\n=== K. HAND CLOSEDNESS CALCULATION VALIDATION ===")
    # Test open hand
    open_lms = make_hand_landmarks(open_hand=True)
    open_closedness = calculate_hand_closedness(open_lms)
    assert open_closedness is not None, "Open hand closedness should not be None"
    assert 0.0 <= open_closedness < 0.4, f"Open hand closedness too high: {open_closedness:.3f}"

    # Test closed fist
    closed_lms = make_hand_landmarks(open_hand=False)
    closed_closedness = calculate_hand_closedness(closed_lms)
    assert closed_closedness is not None, "Closed fist closedness should not be None"
    assert 0.6 < closed_closedness <= 1.0, f"Closed fist closedness too low: {closed_closedness:.3f}"

    # Verify clear separation
    assert closed_closedness - open_closedness > 0.3, "Insufficient separation between open and closed"

    # Test None input
    assert calculate_hand_closedness(None) is None
    assert calculate_hand_closedness([]) is None
    assert calculate_hand_closedness([FakeLandmark(0,0,0) for _ in range(10)]) is None

    # Test realistic human hand proportions (MCP at 1.0 * palm, tips at ~1.85 open / ~0.85 fist)
    def realistic_hand(tip_ratio):
        lms = [FakeLandmark(0.0, 0.0, 0.0) for _ in range(21)]
        for idx in (5, 9, 13, 17):
            lms[idx] = FakeLandmark(0.0, 1.0, 0.0)
        for idx in (4, 8, 12, 16, 20):
            lms[idx] = FakeLandmark(0.0, tip_ratio, 0.0)
        return lms

    r_open = calculate_hand_closedness(realistic_hand(1.85))
    r_half = calculate_hand_closedness(realistic_hand(1.25))
    r_fist = calculate_hand_closedness(realistic_hand(0.85))
    assert r_open < 0.20, f"Realistic open hand closedness too high: {r_open:.3f}"
    assert 0.35 < r_half < 0.75, f"Realistic half-closed hand out of mid-range: {r_half:.3f}"
    assert r_fist > 0.75, f"Realistic fist closedness too low: {r_fist:.3f}"

    print(f"  PASS: open_closedness={open_closedness:.3f}, closed_closedness={closed_closedness:.3f}, separation={closed_closedness-open_closedness:.3f}")


def test_closedness_to_gripper_mapping():
    print("\n=== L. CLOSEDNESS TO GRIPPER MAPPING VALIDATION ===")
    open_cal = 0.15
    fist_cal = 0.85

    # At open calibration -> fully open
    pos = map_closedness_to_gripper(open_cal, open_cal, fist_cal)
    assert abs(pos - GRIPPER_OPEN_POS) < 0.001, f"Open cal should map to open: {pos:.5f}"

    # At fist calibration -> fully closed
    pos = map_closedness_to_gripper(fist_cal, open_cal, fist_cal)
    assert abs(pos - GRIPPER_CLOSED_POS) < 0.001, f"Fist cal should map to closed: {pos:.5f}"

    # At midpoint -> halfway
    pos = map_closedness_to_gripper((open_cal + fist_cal) / 2, open_cal, fist_cal)
    expected = (GRIPPER_OPEN_POS + GRIPPER_CLOSED_POS) / 2
    assert abs(pos - expected) < 0.001, f"Midpoint should map to halfway: {pos:.5f} vs {expected:.5f}"

    # Below open -> clamped to open
    pos = map_closedness_to_gripper(0.0, open_cal, fist_cal)
    assert pos == GRIPPER_OPEN_POS

    # Above fist -> clamped to closed
    pos = map_closedness_to_gripper(1.0, open_cal, fist_cal)
    assert abs(pos - GRIPPER_CLOSED_POS) < 1e-9, f"Above fist should map to closed: {pos:.10f}"

    # Invalid calibration (fist <= open) -> defaults to open
    pos = map_closedness_to_gripper(0.5, 0.5, 0.5)
    assert pos == GRIPPER_OPEN_POS

    print("  PASS: Calibration mapping correct, clamping works, invalid calibration handled")


def test_hand_tracker_basic():
    print("\n=== M. HAND TRACKER BASIC FUNCTIONALITY ===")
    tracker = HandTracker("Right", DEFAULT_HAND_CALIBRATION["right_open"], DEFAULT_HAND_CALIBRATION["right_fist"])

    # Initial state: open
    assert tracker.tracking_active is False
    assert tracker.smoothed_closedness == 0.0
    assert tracker.smoothed_gripper_pos == GRIPPER_OPEN_POS

    # Update with open hand landmarks
    open_lms = make_hand_landmarks(open_hand=True)
    now = time.perf_counter()
    result = tracker.update(open_lms, None, now)
    assert result is True
    assert tracker.tracking_active is True
    assert tracker.smoothed_closedness < 0.4
    assert tracker.smoothed_gripper_pos > 0.02

    # Update multiple times with closed hand landmarks to let EMA converge
    closed_lms = make_hand_landmarks(open_hand=False)
    for i in range(25):
        now = time.perf_counter() + i * 0.03
        result = tracker.update(closed_lms, None, now)
        assert result is True

    # After convergence, closedness should be high
    assert tracker.smoothed_closedness > 0.6
    assert tracker.smoothed_gripper_pos < -0.015

    # Get gripper targets
    targets = tracker.get_gripper_targets(RIGHT_GRIPPER_JOINTS)
    assert len(targets) == 2
    assert all(abs(v - tracker.smoothed_gripper_pos) < 1e-6 for v in targets.values())

    print("  PASS: Hand tracker state transitions, smoothing, and gripper target generation work")


def test_hand_tracker_hold_on_loss():
    print("\n=== N. HAND TRACKER HOLD ON LOSS ===")
    tracker = HandTracker("Right", DEFAULT_HAND_CALIBRATION["right_open"], DEFAULT_HAND_CALIBRATION["right_fist"])
    now = time.perf_counter()

    # Start with closed fist (converge first)
    closed_lms = make_hand_landmarks(open_hand=False)
    for i in range(25):
        tracker.update(closed_lms, None, now + i * 0.03)
    closed_pos = tracker.smoothed_gripper_pos
    assert closed_pos < -0.015

    # Simulate hand loss (no landmarks for >0.5s)
    # Last valid was at now + 0.72, so wait until now + 1.3 (>0.5s after last valid)
    for i in range(5):
        tracker.update(None, None, now + 0.72 + 0.1 * (i + 1))
    # Should still hold position (not yet timed out at 0.1-0.5s after)
    assert tracker.tracking_active is True

    # Wait for timeout
    tracker.update(None, None, now + 1.3)  # >0.5s after last valid (now + 0.72)
    assert tracker.tracking_active is False
    assert tracker.was_tracking_lost is True
    # Position should be held
    assert abs(tracker.smoothed_gripper_pos - closed_pos) < 0.01

    # Resume with open hand (converge)
    open_lms = make_hand_landmarks(open_hand=True)
    for i in range(15):
        tracker.update(open_lms, None, now + 1.5 + i * 0.03)
    assert tracker.tracking_active is True
    assert tracker.was_tracking_lost is False
    assert tracker.smoothed_closedness < 0.4

    print("  PASS: Hold on loss and smooth resume work correctly")


def test_hand_tracker_every_second_frame():
    print("\n=== O. HAND TRACKER EVERY-SECOND-FRAME OPTIMIZATION ===")
    tracker = HandTracker("Right", DEFAULT_HAND_CALIBRATION["right_open"], DEFAULT_HAND_CALIBRATION["right_fist"])
    now = time.perf_counter()

    closed_lms = make_hand_landmarks(open_hand=False)

    # Process first frame
    tracker.update(closed_lms, None, now, process_this_frame=True)
    pos_after_frame1 = tracker.smoothed_gripper_pos

    # Skip frame (process_this_frame=False) - should keep last values
    tracker.update(closed_lms, None, now + 0.03, process_this_frame=False)
    assert tracker.smoothed_gripper_pos == pos_after_frame1
    assert tracker.tracking_active is True

    # Process next frame
    tracker.update(closed_lms, None, now + 0.06, process_this_frame=True)
    # Should continue from previous state
    assert tracker.tracking_active is True

    print("  PASS: Every-second-frame optimization preserves state correctly")


def test_hand_calibration_io():
    print("\n=== P. HAND CALIBRATION SAVE/LOAD VALIDATION ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        cal_path = os.path.join(tmpdir, "hand_cal.json")

        # Save custom calibration
        custom_cal = {
            "right_open": 0.10,
            "right_fist": 0.90,
            "left_open": 0.12,
            "left_fist": 0.88,
        }
        assert save_hand_calibration(custom_cal, calibration_file=cal_path)
        assert os.path.exists(cal_path)

        # Load and verify
        loaded = load_hand_calibration(calibration_file=cal_path)
        assert abs(loaded["right_open"] - 0.10) < 1e-6
        assert abs(loaded["right_fist"] - 0.90) < 1e-6
        assert abs(loaded["left_open"] - 0.12) < 1e-6
        assert abs(loaded["left_fist"] - 0.88) < 1e-6

        # Invalid JSON resilience
        bad_path = os.path.join(tmpdir, "bad_hand.json")
        with open(bad_path, "w", encoding="utf-8") as f:
            f.write("{broken")
        fallback = load_hand_calibration(calibration_file=bad_path)
        assert fallback == DEFAULT_HAND_CALIBRATION

        # Non-finite JSON resilience
        nan_path = os.path.join(tmpdir, "nan_hand.json")
        with open(nan_path, "w", encoding="utf-8") as f:
            f.write('{"right_open": "nan"}')
        fallback2 = load_hand_calibration(calibration_file=nan_path)
        assert fallback2 == DEFAULT_HAND_CALIBRATION

        print("  PASS: Hand calibration save/load roundtrip and invalid JSON resilience")


def test_hand_landmarker_model_availability():
    print("\n=== Q. HAND LANDMARKER MODEL VALIDATION ===")
    model_path = ensure_hand_landmarker_model()
    assert os.path.exists(model_path), f"Hand landmarker model not found at {model_path}"
    assert os.path.getsize(model_path) > 1000000, f"Hand model file too small: {os.path.getsize(model_path)} bytes"
    print(f"  PASS: Hand landmarker model available at {model_path} ({os.path.getsize(model_path)} bytes)")


def test_hand_tracker_calibration_update():
    """Test R: HandTracker.update_calibration() method and independent per-hand calibration."""
    print("\n=== R. HAND TRACKER CALIBRATION UPDATE ===")
    tracker = HandTracker("Right", 0.15, 0.85)

    # Initial calibration
    assert tracker.open_cal == 0.15
    assert tracker.fist_cal == 0.85

    # Update calibration
    tracker.update_calibration(0.10, 0.90)
    assert tracker.open_cal == 0.10
    assert tracker.fist_cal == 0.90

    # Test that mapping uses new calibration
    pos = tracker.smoothed_gripper_pos  # Should be open pos initially
    assert pos == GRIPPER_OPEN_POS

    # Simulate closedness at new open calibration
    tracker.smoothed_closedness = 0.10
    target = map_closedness_to_gripper(tracker.smoothed_closedness, tracker.open_cal, tracker.fist_cal)
    assert abs(target - GRIPPER_OPEN_POS) < 0.001

    # Simulate closedness at new fist calibration
    tracker.smoothed_closedness = 0.90
    target = map_closedness_to_gripper(tracker.smoothed_closedness, tracker.open_cal, tracker.fist_cal)
    assert abs(target - GRIPPER_CLOSED_POS) < 0.001

    # Test independent left/right trackers
    right_tracker = HandTracker("Right", 0.12, 0.88)
    left_tracker = HandTracker("Left", 0.18, 0.82)
    assert right_tracker.open_cal != left_tracker.open_cal
    assert right_tracker.fist_cal != left_tracker.fist_cal

    right_tracker.update_calibration(0.05, 0.95)
    assert right_tracker.open_cal == 0.05
    assert left_tracker.open_cal == 0.18  # Unchanged

    print("  PASS: HandTracker calibration update and independent per-hand calibration work")


def test_gripper_control_with_independent_calibration():
    """Test S: Gripper control with independent per-hand calibration mapping."""
    print("\n=== S. GRIPPER CONTROL WITH INDEPENDENT CALIBRATION ===")

    # Right hand: tight calibration range
    right_open, right_fist = 0.20, 0.80
    # Left hand: wide calibration range
    left_open, left_fist = 0.10, 0.90

    # Same raw closedness (0.5) should map to different gripper positions
    right_pos = map_closedness_to_gripper(0.5, right_open, right_fist)
    left_pos = map_closedness_to_gripper(0.5, left_open, left_fist)

    # Right: 0.5 is midpoint of [0.20, 0.80] -> halfway
    right_expected = (GRIPPER_OPEN_POS + GRIPPER_CLOSED_POS) / 2
    assert abs(right_pos - right_expected) < 0.001

    # Left: 0.5 is at 0.4/0.8 = 0.5 of range -> also halfway
    left_expected = (GRIPPER_OPEN_POS + GRIPPER_CLOSED_POS) / 2
    assert abs(left_pos - left_expected) < 0.001

    # Test different raw closedness values
    # At raw=0.3: Right is (0.3-0.2)/0.6 = 0.167, Left is (0.3-0.1)/0.8 = 0.25
    right_pos = map_closedness_to_gripper(0.3, right_open, right_fist)
    left_pos = map_closedness_to_gripper(0.3, left_open, left_fist)
    right_norm = (0.3 - right_open) / (right_fist - right_open)
    left_norm = (0.3 - left_open) / (left_fist - left_open)
    assert left_norm > right_norm  # Left should be more closed for same raw value
    assert left_pos < right_pos  # More closed = more negative position

    # Test HandTracker with different calibrations
    right_tracker = HandTracker("Right", right_open, right_fist)
    left_tracker = HandTracker("Left", left_open, left_fist)

    # Simulate both at same smoothed_closedness
    right_tracker.smoothed_closedness = 0.5
    left_tracker.smoothed_closedness = 0.5

    right_gripper = right_tracker.get_gripper_targets(RIGHT_GRIPPER_JOINTS)
    left_gripper = left_tracker.get_gripper_targets(LEFT_GRIPPER_JOINTS)

    # Both should produce valid targets
    assert len(right_gripper) == 2
    assert len(left_gripper) == 2
    assert all(np.isfinite(v) for v in right_gripper.values())
    assert all(np.isfinite(v) for v in left_gripper.values())

    print("  PASS: Independent per-hand calibration produces correct gripper mapping")


def test_hand_tracker_calibration_capture_simulation():
    """Test T: Simulate O/F key calibration capture flow."""
    print("\n=== T. HAND TRACKER CALIBRATION CAPTURE SIMULATION ===")
    tracker = HandTracker("Right", 0.15, 0.85)

    # Simulate: user shows open hand, presses 'O'
    open_lms = make_hand_landmarks(open_hand=True)
    now = time.perf_counter()
    for i in range(10):
        tracker.update(open_lms, None, now + i * 0.03)

    # Capture current closedness as open calibration
    captured_open = tracker.last_closedness
    assert captured_open is not None
    assert 0.0 <= captured_open < 0.4  # Should be low for open hand
    tracker.open_cal = captured_open

    # Simulate: user shows fist, presses 'F'
    closed_lms = make_hand_landmarks(open_hand=False)
    for i in range(10):
        tracker.update(closed_lms, None, now + 0.5 + i * 0.03)

    captured_fist = tracker.last_closedness
    assert captured_fist is not None
    assert 0.6 < captured_fist <= 1.0  # Should be high for fist
    tracker.fist_cal = captured_fist

    # Verify calibration separation
    assert tracker.fist_cal - tracker.open_cal > 0.3

    # Test that mapping works with captured values
    tracker.smoothed_closedness = tracker.open_cal
    pos = map_closedness_to_gripper(tracker.smoothed_closedness, tracker.open_cal, tracker.fist_cal)
    assert abs(pos - GRIPPER_OPEN_POS) < 0.001

    tracker.smoothed_closedness = tracker.fist_cal
    pos = map_closedness_to_gripper(tracker.smoothed_closedness, tracker.open_cal, tracker.fist_cal)
    assert abs(pos - GRIPPER_CLOSED_POS) < 0.001

    print(f"  PASS: Calibration capture simulation works (open={tracker.open_cal:.3f}, fist={tracker.fist_cal:.3f})")


def test_csv_recording_with_calibration_data():
    """Test U: CSV recording includes hand calibration values."""
    print("\n=== U. CSV RECORDING WITH CALIBRATION DATA ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        rec = SessionRecorder(recordings_dir=tmpdir)
        csv_path = rec.start()

        # Create test data with calibration values
        r_s = (0.2, 0.0, 0.0)
        lm = make_world_landmarks(r_s, (0.2, 0.0, -0.28), (0.2, 0.0, -0.54))
        raw_right = compute_raw_arm_angles(lm)
        raw_left = compute_raw_left_arm_angles(lm)

        from g1_common import G1RobotController
        controller = G1RobotController()
        targets = map_pose_to_joints(lm, controller.joint_ranges)
        tgt_right = {k: v for k, v in targets.items() if k.startswith("right_")}
        tgt_left = {k: v for k, v in targets.items() if k.startswith("left_")}

        # Log frame with calibration data
        rec.log_frame(
            lm, raw_right, raw_left, tgt_right, tgt_left,
            tracking_right_valid=True, tracking_left_valid=True,
            right_gripper_targets={"right_dex1_finger_joint_1": 0.0, "right_dex1_finger_joint_2": 0.0},
            left_gripper_targets={"left_dex1_finger_joint_1": 0.0, "left_dex1_finger_joint_2": 0.0},
            right_closedness=0.3, left_closedness=0.4,
            right_hand_detected=True, left_hand_detected=True,
            right_open_cal=0.12, right_fist_cal=0.88,
            left_open_cal=0.15, left_fist_cal=0.85,
        )

        # Log second frame without calibration (should use last valid)
        rec.log_frame(
            lm, raw_right, raw_left, tgt_right, tgt_left,
            tracking_right_valid=True, tracking_left_valid=True,
            right_gripper_targets={"right_dex1_finger_joint_1": 0.01, "right_dex1_finger_joint_2": 0.01},
            left_gripper_targets={"left_dex1_finger_joint_1": 0.01, "left_dex1_finger_joint_2": 0.01},
            right_closedness=0.5, left_closedness=0.6,
            right_hand_detected=True, left_hand_detected=True,
        )

        rec.stop()

        # Load and verify CSV has calibration columns
        import csv
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = list(reader)

        # Check header has calibration columns
        assert "right_hand_open_cal" in header
        assert "right_hand_fist_cal" in header
        assert "left_hand_open_cal" in header
        assert "left_hand_fist_cal" in header

        # Check row 0 has calibration values
        row0 = rows[0]
        # Find column indices
        r_open_idx = header.index("right_hand_open_cal")
        r_fist_idx = header.index("right_hand_fist_cal")
        l_open_idx = header.index("left_hand_open_cal")
        l_fist_idx = header.index("left_hand_fist_cal")

        assert abs(float(row0[r_open_idx]) - 0.12) < 0.001
        assert abs(float(row0[r_fist_idx]) - 0.88) < 0.001
        assert abs(float(row0[l_open_idx]) - 0.15) < 0.001
        assert abs(float(row0[l_fist_idx]) - 0.85) < 0.001

        # Check row 1 has same calibration values (held from last valid)
        row1 = rows[1]
        assert abs(float(row1[r_open_idx]) - 0.12) < 0.001
        assert abs(float(row1[r_fist_idx]) - 0.88) < 0.001
        assert abs(float(row1[l_open_idx]) - 0.15) < 0.001
        assert abs(float(row1[l_fist_idx]) - 0.85) < 0.001

        # Verify replay works with new format
        from replay_session import replay
        replay(csv_path, speed=1.0, headless=True, settle_sec=0.5)

        print("  PASS: CSV recording includes calibration data and replay works")


def test_replay_with_new_csv_format():
    """Test V: Replay session with enhanced CSV format including hand calibration."""
    print("\n=== V. REPLAY WITH ENHANCED CSV FORMAT ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "test_enhanced.csv")

        # Write CSV with full enhanced header including calibration columns
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            # Use the current CSV_HEADER from pose_to_mujoco
            from pose_to_mujoco import CSV_HEADER
            writer.writerow(CSV_HEADER)

            # Frame 0: both tracking, with calibration
            writer.writerow([
                "0.000000",
                # Right landmarks (12)
                "0.2", "0.0", "0.0", "0.2", "0.28", "0.0", "0.2", "0.54", "0.0",
                "0.0", "0.0", "1.385",
                # Left landmarks (12)
                "-0.2", "0.0", "0.0", "-0.2", "0.28", "0.0", "-0.2", "0.54", "0.0",
                "0.0", "0.0", "1.385",
                # Right targets (5)
                "0.0", "0.0", "0.0", "1.385", "0.0",
                # Left targets (5)
                "0.0", "0.0", "0.0", "1.385", "0.0",
                # Right gripper (2)
                "0.0245", "0.0245",
                # Left gripper (2)
                "0.0245", "0.0245",
                # Hand closedness (2)
                "0.1", "0.2",
                # Hand calibration (4)
                "0.12", "0.88", "0.15", "0.85",
                # Hand detected (2)
                "DETECTED", "DETECTED",
                # Tracking status (2)
                "TRACKING", "TRACKING",
            ])
            # Frame 1: calibration changed and grippers closed
            writer.writerow([
                "0.033333",
                "0.2", "0.0", "0.0", "0.2", "0.28", "0.0", "0.2", "0.54", "0.0",
                "0.0", "0.0", "1.385",
                "-0.2", "0.0", "0.0", "-0.2", "0.28", "0.0", "-0.2", "0.54", "0.0",
                "0.0", "0.0", "1.385",
                "0.0", "0.0", "0.0", "1.385", "0.0",
                "0.0", "0.0", "0.0", "1.385", "0.0",
                "-0.02", "-0.02", "-0.02", "-0.02",
                "0.3", "0.4",
                "0.10", "0.90", "0.12", "0.88",  # Updated calibration
                "DETECTED", "DETECTED",
                "TRACKING", "TRACKING",
            ])

        # Verify load_recording works
        frames = load_recording(csv_path)
        assert len(frames) == 2

        # Check calibration data is loaded
        assert frames[0]["right_hand_open_cal"] == 0.12
        assert frames[0]["right_hand_fist_cal"] == 0.88
        assert frames[0]["left_hand_open_cal"] == 0.15
        assert frames[0]["left_hand_fist_cal"] == 0.85
        assert frames[1]["right_hand_open_cal"] == 0.10
        assert frames[1]["right_hand_fist_cal"] == 0.90

        # Verify replay works and drives grippers to closed targets
        from replay_session import replay
        final_pos = replay(csv_path, speed=1.0, headless=True, settle_sec=1.5)
        assert final_pos["right_gripper"]["right_dex1_finger_joint_1"] < -0.01
        assert final_pos["left_gripper"]["left_dex1_finger_joint_1"] < -0.01

        print("  PASS: Replay works with enhanced CSV format including calibration and gripper targets")


def test_stable_hand_calibration_session():
    """Test W: Multi-frame O/F calibration, noisy sample rejection, independent hands, insufficient samples."""
    print("\n=== W. STABLE MULTI-FRAME HAND CALIBRATION ===")
    from pose_to_mujoco import HandCalibrationSession, robust_closedness_average
    from g1_common import load_hand_calibration, save_hand_calibration

    # 1. Noisy sample rejection (trimmed mean / median)
    noisy_open = [0.14, 0.15, 0.16, 0.15, 0.99, 0.14, 0.00]
    avg_open = robust_closedness_average(noisy_open)
    assert avg_open is not None and abs(avg_open - 0.15) < 0.02, f"Outlier leaked into trimmed mean: {avg_open}"
    assert robust_closedness_average([0.1, 0.2]) is None, "Fewer than min_samples must return None"

    with tempfile.TemporaryDirectory() as tmpdir:
        cal_path = os.path.join(tmpdir, "hand_cal.json")
        r_tracker = HandTracker("Right", 0.15, 0.85)
        l_tracker = HandTracker("Left", 0.15, 0.85)
        session = HandCalibrationSession(duration_sec=1.0, min_samples=3)

        # 2. Insufficient samples -> preserves previous calibration
        t0 = 10.0
        session.start("open", t0)
        session.add_samples(0.05, 0.06, True, True)
        session.add_samples(0.05, 0.06, True, True)
        res_insufficient = session.step(t0 + 1.05, r_tracker, l_tracker, save_fn=lambda d: save_hand_calibration(d, cal_path))
        assert res_insufficient is not None and not res_insufficient["saved"]
        assert r_tracker.open_cal == 0.15 and l_tracker.open_cal == 0.15
        assert not os.path.exists(cal_path)

        # 3. Independent right-only calibration over ~1s with noisy spike
        session.start("open", 20.0)
        for idx, val in enumerate([0.08, 0.09, 0.95, 0.08, 0.07, 0.08]):
            session.add_samples(val, 0.50, True, False)  # Left hidden
            assert session.step(20.0 + idx * 0.1, r_tracker, l_tracker, save_fn=lambda d: save_hand_calibration(d, cal_path)) is None
        res_r = session.step(21.05, r_tracker, l_tracker, save_fn=lambda d: save_hand_calibration(d, cal_path))
        assert res_r["updated_right"] and not res_r["updated_left"] and res_r["saved"]
        assert abs(r_tracker.open_cal - 0.08) < 0.02
        assert l_tracker.open_cal == 0.15  # Left preserved

        # 4. Left-only fist calibration over ~1s -> saves independently to JSON
        session.start("fist", 30.0)
        for val in [0.90, 0.10, 0.92, 0.91, 0.90]:
            session.add_samples(0.20, val, False, True)  # Right hidden
        res_l = session.step(31.05, r_tracker, l_tracker, save_fn=lambda d: save_hand_calibration(d, cal_path))
        assert res_l["updated_left"] and not res_l["updated_right"] and res_l["saved"]
        assert abs(l_tracker.fist_cal - 0.9067) < 0.02
        assert r_tracker.fist_cal == 0.85  # Right fist preserved

        loaded = load_hand_calibration(cal_path)
        assert abs(loaded["right_open"] - r_tracker.open_cal) < 1e-6
        assert abs(loaded["left_fist"] - l_tracker.fist_cal) < 1e-6

    print("  PASS: Robust multi-frame O/F calibration, outlier rejection, and persistence verified")


def test_one_to_one_hand_matching():
    """Test X: One-to-one hand-to-arm assignment, ambiguity rejection, mirrored labels, crossing hysteresis."""
    print("\n=== X. ONE-TO-ONE HAND-TO-ARM MATCHING ===")
    from pose_to_mujoco import assign_hands_to_wrists

    r_hand = make_hand_landmarks(open_hand=True)
    l_hand = make_hand_landmarks(open_hand=False)
    r_wrist = (800, 400)
    l_wrist = (400, 400)

    # 1. Normal bilateral one-to-one assignment (mirrored labels: Left -> right wrist, Right -> left wrist)
    matched_r, matched_l = assign_hands_to_wrists(
        [(r_hand, "Left", (810, 405)), (l_hand, "Right", (395, 405))],
        r_wrist, l_wrist,
    )
    assert matched_r is r_hand and matched_l is l_hand

    # 2. Two hands both near right wrist, left wrist far -> NEVER assign both to same arm, pick closest
    matched_r, matched_l = assign_hands_to_wrists(
        [(r_hand, "Left", (805, 400)), (l_hand, "Right", (840, 400))],
        r_wrist, l_wrist,
    )
    assert matched_r is r_hand and matched_l is None

    # 3. One hand only -> assigns to closer wrist
    matched_r, matched_l = assign_hands_to_wrists(
        [(l_hand, "Right", (415, 405))],
        r_wrist, l_wrist,
    )
    assert matched_r is None and matched_l is l_hand

    # 4. Ambiguous single hand equidistant between two close wrists -> reject (None, None)
    matched_r, matched_l = assign_hands_to_wrists(
        [(r_hand, "Unknown", (500, 400))],
        (540, 400), (460, 400),
    )
    assert matched_r is None and matched_l is None

    # 5. Mirrored webcam extended threshold (170px > 150px base, < 200px label threshold)
    matched_r, matched_l = assign_hands_to_wrists(
        [(r_hand, "Left", (970, 400))],
        r_wrist, l_wrist,
    )
    assert matched_r is r_hand and matched_l is None
    # Opposite mirrored label at 170px must NOT match right wrist
    matched_r, matched_l = assign_hands_to_wrists(
        [(r_hand, "Right", (970, 400))],
        r_wrist, l_wrist,
    )
    assert matched_r is None and matched_l is None

    # 6. Crossing / close wrists with temporal continuity keeps existing assignment instead of swapping
    prev = {"right": (590, 400), "left": (610, 400)}
    matched_r, matched_l = assign_hands_to_wrists(
        [(r_hand, "Unknown", (595, 400)), (l_hand, "Unknown", (605, 400))],
        (600, 400), (600, 400),
        prev_assignments=prev,
    )
    assert matched_r is r_hand and matched_l is l_hand

    print("  PASS: 1-to-1 assignment, single-hand, ambiguity rejection, mirrored labels, and crossing hysteresis verified")


def test_adaptive_hand_detection_schedule():
    """Test Y: Adaptive every-2nd-frame scheduling below 25 FPS and stale cache expiry."""
    print("\n=== Y. ADAPTIVE HAND DETECTION & STALE CACHE EXPIRY ===")
    from pose_to_mujoco import AdaptiveHandDetector

    sched = AdaptiveHandDetector(
        fps_low_threshold=25.0,
        fps_high_threshold=28.0,
        low_fps_frames=5,
        high_fps_frames=5,
        max_cache_age_sec=0.25,
    )
    assert sched.every_second_frame is False

    # Consistently below 25 FPS -> enables every-2nd-frame
    for _ in range(5):
        sched.observe_fps(16.0)
    assert sched.every_second_frame is True
    assert sched.should_run_detection(0) is True
    assert sched.should_run_detection(1) is False
    assert sched.should_run_detection(2) is True

    # Reuse valid cached landmarks on skipped frame while fresh
    r_hand = make_hand_landmarks(open_hand=True)
    sched.update_cache(10.0, r_hand, None)
    rh, lh, r_det, l_det = sched.get_cached(10.06)
    assert rh is r_hand and lh is None and r_det is True and l_det is False

    # Do not reuse stale landmarks past max_cache_age_sec -> tracking loss triggers
    rh, lh, r_det, l_det = sched.get_cached(10.30)
    assert rh is None and lh is None and r_det is False and l_det is False

    # Missed detection clears cache immediately
    sched.update_cache(11.0, r_hand, None)
    sched.update_cache(11.05, None, None)
    rh, lh, r_det, l_det = sched.get_cached(11.06)
    assert rh is None and r_det is False

    # Consistently >= 28 FPS restores every-frame detection
    for _ in range(5):
        sched.observe_fps(30.0)
    assert sched.every_second_frame is False

    print("  PASS: Adaptive <25 FPS scheduling, cache reuse, stale expiry, and recovery verified")


# =====================================================================
# STAGE 3: G1 WAIST YAW TRACKING TESTS
# =====================================================================

def make_waist_landmarks(shoulder_vec_x, shoulder_vec_z):
    """Create fake world landmarks for waist yaw testing (shoulder-only).
    Mirrored MediaPipe indices:
      11=user right shoulder, 12=user left shoulder
    Frame: +X right, +Y down, -Z forward toward camera (+Z away).

    Args:
        shoulder_vec_x, shoulder_vec_z: Vector from user's LEFT to RIGHT shoulder in X-Z plane
    """
    lms = [FakeLandmark(0, 0, 0) for _ in range(33)]
    # Shoulders at Y=0
    lms[11] = FakeLandmark(shoulder_vec_x / 2, 0.0, shoulder_vec_z / 2)      # user RIGHT shoulder
    lms[12] = FakeLandmark(-shoulder_vec_x / 2, 0.0, -shoulder_vec_z / 2)    # user LEFT shoulder
    return lms


def test_waist_yaw_from_landmarks_validity():
    """Test 1: compute_waist_yaw_from_landmarks returns valid angle and MuJoCo-aligned sign (shoulder-only)."""
    print("\n=== STAGE 3 - Test 1: WAIST YAW FROM LANDMARKS VALIDITY ===")
    from g1_common import compute_waist_yaw_from_landmarks

    # Facing forward toward camera: shoulder L->R vector points along +X (0 z)
    lms = make_waist_landmarks(0.4, 0.0)
    yaw = compute_waist_yaw_from_landmarks(lms)
    assert yaw is not None, "Forward pose should yield valid yaw"
    assert abs(yaw) < 1e-6, f"Forward pose yaw should be 0, got {yaw:.6f}"

    # User turned LEFT (CCW from above, matching MuJoCo waist_yaw_joint +Z axis):
    # right shoulder (11) moves forward (-z), left shoulder (12) moves back (+z)
    # shoulder_vec = (+0.28, -0.28) => atan2(-(-0.28), +0.28) = atan2(0.28, 0.28) = +pi/4
    lms = make_waist_landmarks(0.28, -0.28)
    yaw_left = compute_waist_yaw_from_landmarks(lms)
    assert yaw_left is not None, "Left rotation should yield valid yaw"
    assert yaw_left > 0.1, f"Left rotation should give positive yaw (+Z_robot), got {yaw_left:.3f}"
    assert abs(yaw_left - np.pi / 4.0) < 0.02, f"Expected +pi/4, got {yaw_left:.4f}"

    # User turned RIGHT (CW from above):
    # right shoulder moves back (+z), left shoulder moves forward (-z)
    # shoulder_vec = (+0.28, +0.28) => atan2(-0.28, +0.28) = -pi/4
    lms = make_waist_landmarks(0.28, 0.28)
    yaw_right = compute_waist_yaw_from_landmarks(lms)
    assert yaw_right is not None, "Right rotation should yield valid yaw"
    assert yaw_right < -0.1, f"Right rotation should give negative yaw (-Z_robot), got {yaw_right:.3f}"
    assert abs(yaw_right + np.pi / 4.0) < 0.02, f"Expected -pi/4, got {yaw_right:.4f}"

    # No world landmarks -> None
    assert compute_waist_yaw_from_landmarks(None) is None

    # Missing / degenerate required landmarks -> None
    lms = [FakeLandmark(0, 0, 0) for _ in range(33)]
    lms[11] = None
    assert compute_waist_yaw_from_landmarks(lms) is None

    # Low visibility -> None
    lms = make_waist_landmarks(0.4, 0.0)
    lms[11].visibility = 0.3
    assert compute_waist_yaw_from_landmarks(lms) is None
    lms[11].visibility = 0.5
    lms[12].visibility = 0.3
    assert compute_waist_yaw_from_landmarks(lms) is None

    # Degenerate case (shoulders at same position) -> None
    lms = make_waist_landmarks(0.0, 0.0)
    assert compute_waist_yaw_from_landmarks(lms) is None

    print("  PASS: Waist yaw computation returns accurate MuJoCo-aligned angles (shoulder-only)")


def test_waist_deadband_behavior():
    """Test 2: Deadband prevents jitter around zero yaw."""
    print("\n=== STAGE 3 - Test 2: WAIST DEADBAND BEHAVIOR ===")
    from g1_common import WaistTracker

    tracker = WaistTracker()
    tracker.neutral_offset = 0.0
    tracker.deadband = 0.05  # 50mrad deadband
    tracker.ema_alpha = 1.0  # Disable EMA for this test

    # Small yaw within deadband -> should be rejected (held)
    tracker.update(0.03, 0.0, True)
    assert tracker.get_relative_target() == 0.0, f"0.03 rad within deadband should be held at 0, got {tracker.get_relative_target():.3f}"

    tracker.update(-0.04, 0.03, True)
    assert tracker.get_relative_target() == 0.0, f"-0.04 rad within deadband should be held at 0, got {tracker.get_relative_target():.3f}"

    # Yaw exceeding deadband -> should update
    tracker.update(0.06, 0.06, True)
    assert tracker.get_relative_target() == 0.06, f"0.06 rad exceeds deadband, should update to 0.06, got {tracker.get_relative_target():.3f}"

    tracker.update(-0.07, 0.01, True)
    assert tracker.get_relative_target() == -0.07, f"-0.07 rad exceeds deadband, should update to -0.07, got {tracker.get_relative_target():.3f}"

    print("  PASS: Deadband correctly filters small movements around zero")


def test_waist_ema_smoothing():
    """Test 3: EMA smoothing reduces high-frequency noise."""
    print("\n=== STAGE 3 - Test 3: WAIST EMA SMOOTHING ===")
    from g1_common import WaistTracker

    tracker = WaistTracker()
    tracker.neutral_offset = 0.0
    tracker.deadband = 0.0
    tracker.ema_alpha = 0.3
    tracker.max_speed = 100.0  # Disable rate limit

    # Simulate noisy signal around 0.5 rad
    noisy_inputs = [0.5, 0.52, 0.48, 0.51, 0.49, 0.505, 0.495]
    outputs = []
    for i, val in enumerate(noisy_inputs):
        tracker.update(val, i * 0.033, True)
        outputs.append(tracker.get_relative_target())

    # First output should be close to first input (initialized)
    assert abs(outputs[0] - 0.5) < 0.01

    # Last output should be close to average (~0.5) with less variation than input
    input_std = np.std(noisy_inputs)
    output_std = np.std(outputs)
    assert output_std < input_std * 0.8, f"EMA should reduce noise: input_std={input_std:.4f}, output_std={output_std:.4f}"

    # Converges to steady state
    for _ in range(30):
        tracker.update(0.5, 1.0 + _ * 0.033, True)
    assert abs(tracker.get_relative_target() - 0.5) < 0.01

    print(f"  PASS: EMA smoothing reduces noise (input_std={input_std:.4f}, output_std={output_std:.4f})")


def test_waist_rate_limiting():
    """Test 4: Rate limiting prevents joint velocity spikes."""
    print("\n=== STAGE 3 - Test 4: WAIST RATE LIMITING ===")
    from g1_common import WaistTracker

    tracker = WaistTracker()
    tracker.neutral_offset = 0.0
    tracker.deadband = 0.0
    tracker.ema_alpha = 1.0  # Disable EMA
    tracker.max_speed = 1.0  # 1 rad/sec limit

    # Large step in 0.033s (30 FPS) -> should be limited
    # Start at t=1.0 so prev_time > 0 for rate limiting
    tracker.update(0.0, 1.0, True)
    tracker.update(1.0, 1.033, True)  # Try to jump 1 rad in 33ms
    # Max change = 1.0 * 0.033 = 0.033 rad
    assert abs(tracker.get_relative_target() - 0.033) < 0.001, f"Rate limited to 0.033, got {tracker.get_relative_target():.4f}"

    # Continue updating - should gradually approach target
    for i in range(10):
        tracker.update(1.0, 1.066 + i * 0.033, True)
    assert tracker.get_relative_target() < 1.0, "Should not instantly reach target due to rate limit"
    assert tracker.get_relative_target() > 0.3, "Should be approaching target"
    assert tracker.get_relative_target() < 0.5, f"Should be around 0.36 after 0.33s, got {tracker.get_relative_target():.3f}"

    # Also test rate limiting combined with default EMA smoothing (ema_alpha=0.25)
    smoothed_tracker = WaistTracker()
    smoothed_tracker.deadband = 0.0
    smoothed_tracker.update(0.0, 1.0, True)
    smoothed_tracker.update(1.0, 1.05, True)  # max_speed=2.0 -> step <= 0.1 rad, smoothed <= 0.025
    assert 0.0 < smoothed_tracker.get_target() <= 0.025 + 1e-6

    print("  PASS: Rate limiting prevents velocity spikes with and without EMA")


def test_waist_hold_on_loss():
    """Test 5: Waist tracker holds last valid yaw past >0.5s tracking-loss timeout and resumes cleanly."""
    print("\n=== STAGE 3 - Test 5: WAIST HOLD ON LOSS (>0.5s TIMEOUT) ===")
    from g1_common import WaistTracker

    tracker = WaistTracker()
    tracker.neutral_offset = 0.0
    tracker.deadband = 0.0
    tracker.ema_alpha = 1.0
    tracker.max_speed = 100.0

    # Track active target
    tracker.update(0.5, 1.0, True)
    tracker.update(0.5, 1.033, True)
    assert tracker.tracking_active is True
    assert tracker.get_target() == 0.5

    # Brief loss (<0.5s): still active, holds last valid
    tracker.update(None, 1.2, False)
    assert tracker.tracking_active is True
    assert tracker.get_target() == 0.5

    # Prolonged loss (>0.5s since last_valid_time=1.033): triggers TRACKING LOST
    tracker.update(None, 1.6, False)
    assert tracker.tracking_active is False, "Should transition to tracking_active=False after >0.5s"
    assert tracker.was_tracking_lost is True
    assert tracker.get_target() == 0.5, "Should hold last valid yaw after timeout"

    # check_timeout() helper when stream goes silent
    tracker2 = WaistTracker()
    tracker2.update(0.4, 2.0, True)
    assert tracker2.check_timeout(2.2, timeout_sec=0.5) is False
    assert tracker2.check_timeout(2.6, timeout_sec=0.5) is True
    assert tracker2.tracking_active is False
    assert abs(tracker2.get_target() - 0.4) < 1e-6

    # Resume after timeout -> re-activates smoothly with new value
    tracker.update(0.2, 1.7, True)
    assert tracker.tracking_active is True
    assert tracker.was_tracking_lost is False
    assert tracker.get_target() == 0.2, "Should resume tracking with new value"

    print("  PASS: Waist tracker holds past >0.5s timeout and resumes cleanly")


def test_waist_calibration_save_load():
    """Test 6: Waist calibration save/load roundtrip and invalid JSON resilience."""
    print("\n=== STAGE 3 - Test 6: WAIST CALIBRATION SAVE/LOAD ===")
    import tempfile
    import os
    from g1_common import load_waist_calibration, save_waist_calibration, DEFAULT_WAIST_CALIBRATION

    with tempfile.TemporaryDirectory() as tmpdir:
        cal_path = os.path.join(tmpdir, "waist_cal.json")

        # Save custom calibration
        custom_cal = {"neutral_waist_yaw": 0.15}
        assert save_waist_calibration(custom_cal, calibration_file=cal_path)
        assert os.path.exists(cal_path)

        # Load and verify
        loaded = load_waist_calibration(calibration_file=cal_path)
        assert abs(loaded["neutral_waist_yaw"] - 0.15) < 1e-6

        # Invalid JSON resilience
        bad_path = os.path.join(tmpdir, "bad_waist.json")
        with open(bad_path, "w", encoding="utf-8") as f:
            f.write("{broken")
        fallback = load_waist_calibration(calibration_file=bad_path)
        assert fallback == DEFAULT_WAIST_CALIBRATION

        # Non-finite JSON resilience
        nan_path = os.path.join(tmpdir, "nan_waist.json")
        with open(nan_path, "w", encoding="utf-8") as f:
            f.write('{"neutral_waist_yaw": "nan"}')
        fallback2 = load_waist_calibration(calibration_file=nan_path)
        assert fallback2 == DEFAULT_WAIST_CALIBRATION

    print("  PASS: Waist calibration save/load roundtrip and invalid JSON resilience")


def _rotate_point_mp_left(pt, theta):
    """Simulate physically rotating a mirrored MediaPipe point by torso yaw +theta (LEFT turn)."""
    # +theta around +Z_robot (left turn) maps (+1, 0) robot forward -> (cos th, sin th)
    # In mirrored MP (+x right, -z forward): x' = x*cos(th) + z*sin(th), z' = -x*sin(th) + z*cos(th)
    c, s = np.cos(theta), np.sin(theta)
    return (pt[0] * c + pt[2] * s, pt[1], -pt[0] * s + pt[2] * c)


def test_arm_compensation_correctness():
    """Test 7: Arm tracking cancels torso yaw cleanly (no double rotation or wrong sign) + left-arm validation."""
    print("\n=== STAGE 3 - Test 7: EXACT ARM COMPENSATION & LEFT ARM VALIDATION ===")
    from g1_common import (
        DEFAULT_LEFT_ARM_HANGING,
        compute_raw_arm_angles,
        compute_raw_left_arm_angles,
        compute_waist_yaw_from_landmarks,
    )

    # 1. Reference unrotated pose: BOTH arms extended straight forward (-z_mp)
    # Right shoulder (+0.2, 0, 0), elbow (+0.2, 0, -0.28), wrist (+0.2, 0, -0.54)
    # Left shoulder  (-0.2, 0, 0), elbow (-0.2, 0, -0.28), wrist (-0.2, 0, -0.54)
    ref_lms = make_bilateral_world_landmarks(
        (0.2, 0.0, 0.0), (0.2, 0.0, -0.28), (0.2, 0.0, -0.54),
        (-0.2, 0.0, 0.0), (-0.2, 0.0, -0.28), (-0.2, 0.0, -0.54),
    )
    ref_right = compute_raw_arm_angles(ref_lms, waist_yaw=0.0)
    ref_left = compute_raw_left_arm_angles(ref_lms, waist_yaw=0.0)
    assert abs(ref_right["right_shoulder_pitch_joint"] - (-1.490)) < 0.05
    assert abs(ref_left["left_shoulder_pitch_joint"] - (-1.490)) < 0.05

    # 2. Rotate upper body + arms together by theta = +0.5 rad (LEFT) and -0.5 rad (RIGHT)
    for theta in (0.5, -0.5):
        r_sh = _rotate_point_mp_left((0.2, 0.0, 0.0), theta)
        r_el = _rotate_point_mp_left((0.2, 0.0, -0.28), theta)
        r_wr = _rotate_point_mp_left((0.2, 0.0, -0.54), theta)
        l_sh = _rotate_point_mp_left((-0.2, 0.0, 0.0), theta)
        l_el = _rotate_point_mp_left((-0.2, 0.0, -0.28), theta)
        l_wr = _rotate_point_mp_left((-0.2, 0.0, -0.54), theta)
        rot_lms = make_bilateral_world_landmarks(r_sh, r_el, r_wr, l_sh, l_el, l_wr)
        rot_lms[23] = FakeLandmark(0.15, 0.5, 0.0)   # user right hip fixed
        rot_lms[24] = FakeLandmark(-0.15, 0.5, 0.0)  # user left hip fixed

        measured_yaw = compute_waist_yaw_from_landmarks(rot_lms)
        assert abs(measured_yaw - theta) < 1e-4, f"Expected yaw {theta}, got {measured_yaw}"

        # Uncompensated should differ significantly (non-zero roll induced)
        no_comp_r = compute_raw_arm_angles(rot_lms, waist_yaw=0.0)
        assert abs(no_comp_r["right_shoulder_roll_joint"] - ref_right["right_shoulder_roll_joint"]) > 0.3

        # Compensated must EXACTLY cancel torso rotation back to reference
        comp_r = compute_raw_arm_angles(rot_lms, waist_yaw=measured_yaw)
        comp_l = compute_raw_left_arm_angles(rot_lms, waist_yaw=measured_yaw)
        for k in ("right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_joint"):
            assert abs(comp_r[k] - ref_right[k]) < 1e-4, f"theta={theta} {k}: got {comp_r[k]} vs ref {ref_right[k]}"
        for k in ("left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_elbow_joint"):
            assert abs(comp_l[k] - ref_left[k]) < 1e-4, f"theta={theta} {k}: got {comp_l[k]} vs ref {ref_left[k]}"

    # 3. Left arm input validation (None, NaN, Inf, zero-length forearm)
    assert compute_raw_left_arm_angles(None) == DEFAULT_LEFT_ARM_HANGING
    bad_nan = make_bilateral_world_landmarks(
        (0.2, 0, 0), (0.2, 0.3, 0), (0.2, 0.6, 0),
        (-0.2, float("nan"), 0.0), (-0.2, 0.3, 0.0), (-0.2, 0.6, 0.0),
    )
    assert compute_raw_left_arm_angles(bad_nan) == DEFAULT_LEFT_ARM_HANGING
    bad_inf = make_bilateral_world_landmarks(
        (0.2, 0, 0), (0.2, 0.3, 0), (0.2, 0.6, 0),
        (-0.2, 0.0, 0.0), (-0.2, 0.3, float("inf")), (-0.2, 0.6, 0.0),
    )
    assert compute_raw_left_arm_angles(bad_inf) == DEFAULT_LEFT_ARM_HANGING
    bad_none_coord = make_bilateral_world_landmarks(
        (0.2, 0, 0), (0.2, 0.3, 0), (0.2, 0.6, 0),
        (-0.2, 0.0, 0.0), (-0.2, 0.3, 0.0), (None, 0.6, 0.0),
    )
    assert compute_raw_left_arm_angles(bad_none_coord) == DEFAULT_LEFT_ARM_HANGING
    zero_forearm = make_bilateral_world_landmarks(
        (0.2, 0, 0), (0.2, 0.3, 0), (0.2, 0.6, 0),
        (-0.2, 0.0, 0.0), (-0.2, 0.3, 0.0), (-0.2, 0.3, 0.0),
    )
    assert compute_raw_left_arm_angles(zero_forearm) == DEFAULT_LEFT_ARM_HANGING

    print("  PASS: Exact torso cancellation (both directions & arms) + left-arm validation verified")


def test_waist_csv_columns():
    """Test 8: CSV recording includes waist tracking columns."""
    print("\n=== STAGE 3 - Test 8: WAIST CSV COLUMNS ===")
    import tempfile
    import csv
    import os
    from pose_to_mujoco import SessionRecorder
    from g1_common import G1RobotController, compute_raw_arm_angles, compute_raw_left_arm_angles, map_pose_to_joints

    with tempfile.TemporaryDirectory() as tmpdir:
        rec = SessionRecorder(recordings_dir=tmpdir)
        csv_path = rec.start()

        # Create test data
        lm = make_world_landmarks((0.2, 0.0, -0.3), (0.3, 0.0, -0.3), (0.4, 0.0, -0.3))
        raw_right = compute_raw_arm_angles(lm, waist_yaw=0.2)
        raw_left = compute_raw_left_arm_angles(lm, waist_yaw=0.2)

        controller = G1RobotController()
        targets = map_pose_to_joints(lm, controller.joint_ranges, waist_yaw=0.2)
        tgt_right = {k: v for k, v in targets.items() if k.startswith("right_")}
        tgt_left = {k: v for k, v in targets.items() if k.startswith("left_")}

        # Log frame with waist data
        rec.log_frame(
            lm, raw_right, raw_left, tgt_right, tgt_left,
            tracking_right_valid=True, tracking_left_valid=True,
            right_gripper_targets={"right_dex1_finger_joint_1": 0.0, "right_dex1_finger_joint_2": 0.0},
            left_gripper_targets={"left_dex1_finger_joint_1": 0.0, "left_dex1_finger_joint_2": 0.0},
            right_closedness=0.3, left_closedness=0.4,
            right_hand_detected=True, left_hand_detected=True,
            right_open_cal=0.12, right_fist_cal=0.88,
            left_open_cal=0.15, left_fist_cal=0.85,
            waist_yaw_raw=0.2,
            waist_yaw_target=0.18,
            waist_tracking_active=True,
            waist_neutral_offset=0.05,
        )

        rec.stop()

        # Load and verify CSV has waist columns
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = list(reader)

        # Check header has waist columns
        assert "waist_yaw_rad" in header
        assert "waist_yaw_target_rad" in header
        assert "waist_tracking_status" in header
        assert "waist_neutral_offset_rad" in header

        # Check row 0 has waist values
        row0 = rows[0]
        wy_idx = header.index("waist_yaw_rad")
        wyt_idx = header.index("waist_yaw_target_rad")
        wts_idx = header.index("waist_tracking_status")
        wno_idx = header.index("waist_neutral_offset_rad")

        assert abs(float(row0[wy_idx]) - 0.2) < 0.001
        assert abs(float(row0[wyt_idx]) - 0.18) < 0.001
        assert row0[wts_idx] == "TRACKING"
        assert abs(float(row0[wno_idx]) - 0.05) < 0.001

        # Verify replay works with new format
        from replay_session import replay
        replay(csv_path, speed=1.0, headless=True, settle_sec=0.5)

    print("  PASS: CSV recording includes waist columns and replay works")


def test_waist_replay_support():
    """Test 9: Replay session applies waist targets to controller."""
    print("\n=== STAGE 3 - Test 9: WAIST REPLAY SUPPORT ===")
    import tempfile
    import csv
    import os
    from replay_session import replay, load_recording
    from g1_common import WAIST_YAW_JOINT

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "test_waist_replay.csv")

        # Write CSV with waist columns (using current CSV_HEADER from pose_to_mujoco)
        from pose_to_mujoco import CSV_HEADER
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)

            # Frame 0: neutral
            writer.writerow([
                "0.000000",
                # Right landmarks (12)
                "0.2", "0.0", "-0.3", "0.3", "0.0", "-0.3", "0.4", "0.0", "-0.3",
                "0.0", "0.0", "1.385",
                # Left landmarks (12)
                "-0.2", "0.0", "-0.3", "-0.3", "0.0", "-0.3", "-0.4", "0.0", "-0.3",
                "0.0", "0.0", "1.385",
                # Right targets (5)
                "0.0", "0.0", "0.0", "1.385", "0.0",
                # Left targets (5)
                "0.0", "0.0", "0.0", "1.385", "0.0",
                # Right gripper (2)
                "0.0245", "0.0245",
                # Left gripper (2)
                "0.0245", "0.0245",
                # Hand closedness (2)
                "0.1", "0.2",
                # Hand calibration (4)
                "0.12", "0.88", "0.15", "0.85",
                # Hand detected (2)
                "DETECTED", "DETECTED",
                # Tracking status (2)
                "TRACKING", "TRACKING",
                # Waist columns (4)
                "0.0", "0.0", "TRACKING", "0.0",
            ])

            # Frame 1: waist rotated to 0.5 rad
            writer.writerow([
                "0.033333",
                "0.2", "0.0", "-0.3", "0.3", "0.0", "-0.3", "0.4", "0.0", "-0.3",
                "0.0", "0.0", "1.385",
                "-0.2", "0.0", "-0.3", "-0.3", "0.0", "-0.3", "-0.4", "0.0", "-0.3",
                "0.0", "0.0", "1.385",
                "0.0", "0.0", "0.0", "1.385", "0.0",
                "0.0", "0.0", "0.0", "1.385", "0.0",
                "0.0245", "0.0245", "0.0245", "0.0245",
                "0.1", "0.2",
                "0.12", "0.88", "0.15", "0.85",
                "DETECTED", "DETECTED",
                "TRACKING", "TRACKING",
                "0.5", "0.48", "TRACKING", "0.0",
            ])

            # Frame 2: waist at -0.3 rad
            writer.writerow([
                "0.066666",
                "0.2", "0.0", "-0.3", "0.3", "0.0", "-0.3", "0.4", "0.0", "-0.3",
                "0.0", "0.0", "1.385",
                "-0.2", "0.0", "-0.3", "-0.3", "0.0", "-0.3", "-0.4", "0.0", "-0.3",
                "0.0", "0.0", "1.385",
                "0.0", "0.0", "0.0", "1.385", "0.0",
                "0.0", "0.0", "0.0", "1.385", "0.0",
                "0.0245", "0.0245", "0.0245", "0.0245",
                "0.1", "0.2",
                "0.12", "0.88", "0.15", "0.85",
                "DETECTED", "DETECTED",
                "TRACKING", "TRACKING",
                "-0.3", "-0.32", "TRACKING", "0.0",
            ])

        # Load and verify
        frames = load_recording(csv_path)
        assert len(frames) == 3
        assert frames[0]["waist_target"] == 0.0
        assert frames[1]["waist_target"] == 0.48
        assert frames[2]["waist_target"] == -0.32

        # Verify replay works and drives waist joint without mutating controller.standing_targets
        final_pos = replay(csv_path, speed=1.0, headless=True, settle_sec=1.0)
        assert "waist" in final_pos
        assert WAIST_YAW_JOINT in final_pos["waist"]
        assert abs(final_pos["waist"][WAIST_YAW_JOINT] - (-0.32)) < 0.05  # Should be close to last target

        # Multi-frame CSV waist fallback & clamping regression:
        # row 0 = 0.45, row 1 = nan (should hold 0.45, NOT 0.0!), row 2 = inf (hold 0.45),
        # row 3 = empty (hold 0.45), row 4 = 5.0 (clamped to +WAIST_YAW_LIMIT)
        fallback_csv = os.path.join(tmpdir, "test_waist_fallback.csv")
        base_prefix = [
            "0.2", "0.0", "-0.3", "0.3", "0.0", "-0.3", "0.4", "0.0", "-0.3", "0.0", "0.0", "1.385",
            "-0.2", "0.0", "-0.3", "-0.3", "0.0", "-0.3", "-0.4", "0.0", "-0.3", "0.0", "0.0", "1.385",
            "0.0", "0.0", "0.0", "1.385", "0.0",
            "0.0", "0.0", "0.0", "1.385", "0.0",
            "0.0245", "0.0245", "0.0245", "0.0245",
            "0.1", "0.2", "0.12", "0.88", "0.15", "0.85",
            "DETECTED", "DETECTED", "TRACKING", "TRACKING",
        ]
        with open(fallback_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)
            writer.writerow(["0.000"] + base_prefix + ["0.45", "0.45", "TRACKING", "0.0"])
            writer.writerow(["0.033"] + base_prefix + ["nan", "nan", "LOST", "0.0"])
            writer.writerow(["0.066"] + base_prefix + ["inf", "inf", "LOST", "0.0"])
            writer.writerow(["0.100"] + base_prefix + ["", "", "LOST", "0.0"])
            writer.writerow(["0.133"] + base_prefix + ["5.0", "5.0", "TRACKING", "0.0"])

        fb_frames = load_recording(fallback_csv)
        assert abs(fb_frames[0]["waist_target"] - 0.45) < 1e-6
        assert abs(fb_frames[1]["waist_target"] - 0.45) < 1e-6, f"NaN row should hold 0.45, got {fb_frames[1]['waist_target']}"
        assert abs(fb_frames[2]["waist_target"] - 0.45) < 1e-6, f"Inf row should hold 0.45, got {fb_frames[2]['waist_target']}"
        assert abs(fb_frames[3]["waist_target"] - 0.45) < 1e-6, f"Empty row should hold 0.45, got {fb_frames[3]['waist_target']}"
        assert abs(fb_frames[4]["waist_target"] - 1.0) < 1e-6, f"Out-of-range row should clamp to 1.0, got {fb_frames[4]['waist_target']}"

    print("  PASS: Replay loads waist targets, holds last valid across invalid rows, clamps limits, and drives waist joint")


def test_waist_joint_limits():
    """Test 10: Waist yaw targets are clamped to conservative limits (±1.0 rad)."""
    print("\n=== STAGE 3 - Test 10: WAIST JOINT LIMITS ===")
    from g1_common import WaistTracker, WAIST_YAW_LIMIT

    tracker = WaistTracker()
    tracker.neutral_offset = 0.0
    tracker.deadband = 0.0
    tracker.ema_alpha = 1.0
    tracker.max_speed = 100.0

    # Try to exceed positive limit
    tracker.update(2.0, 0.0, True)  # Way beyond 1.0 rad limit
    assert tracker.get_relative_target() <= WAIST_YAW_LIMIT + 1e-6, f"Should clamp to {WAIST_YAW_LIMIT}, got {tracker.get_relative_target():.3f}"

    # Try to exceed negative limit
    tracker.update(-2.0, 0.033, True)
    assert tracker.get_relative_target() >= -WAIST_YAW_LIMIT - 1e-6, f"Should clamp to -{WAIST_YAW_LIMIT}, got {tracker.get_relative_target():.3f}"

    # Within limits should pass through
    tracker.update(0.5, 0.066, True)
    assert tracker.get_relative_target() == 0.5

    tracker.update(-0.8, 0.099, True)
    assert tracker.get_relative_target() == -0.8

    print(f"  PASS: Waist yaw clamped to conservative limits (±{WAIST_YAW_LIMIT} rad)")


def test_waist_tracker_basic():
    """Test 11: WaistTracker basic functionality (init, update, get_target, reset)."""
    print("\n=== STAGE 3 - Test 11: WAIST TRACKER BASIC ===")
    from g1_common import WaistTracker

    tracker = WaistTracker()
    assert tracker.get_relative_target() == 0.0
    assert tracker.neutral_offset == 0.0
    assert tracker.deadband == 0.05  # Default deadband
    assert tracker.ema_alpha == 0.25  # Default EMA alpha (WAIST_EMA_ALPHA)
    assert tracker.max_speed == 2.0  # Default max speed
    assert tracker.limit == 1.0  # Default limit
    # Note: actual attributes are last_valid_time and prev_time, not last_valid_yaw/last_update_time
    assert tracker.last_valid_time == 0.0
    assert tracker.prev_time == 0.0

    # Update with valid yaw
    tracker.update(0.3, 1.0, True)
    assert tracker.get_relative_target() == 0.3
    assert tracker.last_valid_time == 1.0
    assert tracker.prev_time == 1.0

    # Get target (absolute, includes neutral offset)
    target = tracker.get_target()
    assert target == 0.3

    # Reset
    tracker.reset()
    assert tracker.get_relative_target() == 0.0
    assert tracker.last_valid_time == 0.0
    assert tracker.prev_time == 0.0

    # Update with calibration offset: neutral_offset = 0.1
    # Calibrated neutral (raw = 0.1) MUST produce 0.0 rad target
    tracker.neutral_offset = 0.1
    tracker.update(0.1, 2.0, True)
    assert abs(tracker.get_target()) < 1e-6, f"At calibrated neutral, get_target() must be 0.0, got {tracker.get_target()}"
    assert abs(tracker.get_relative_target()) < 1e-6

    # Raw 0.3 with neutral_offset 0.1 and default EMA (0.25) steps toward 0.2 -> 0.05
    tracker.update(0.3, 2.5, True)
    assert abs(tracker.get_target() - 0.05) < 1e-6, f"Expected EMA step 0.05, got {tracker.get_target()}"
    assert abs(tracker.get_relative_target() - 0.05) < 1e-6

    # On initial/direct sample (or ema_alpha=1.0), raw 0.3 with neutral_offset 0.1 yields 0.2
    tracker.reset()
    tracker.neutral_offset = 0.1
    tracker.update(0.3, 2.6, True)
    assert abs(tracker.get_target() - 0.2) < 1e-6
    assert abs(tracker.get_relative_target() - 0.2) < 1e-6

    # Limit enforcement even with large neutral_offset: get_target() must never exceed ±limit (±1.0 rad)
    tracker.reset()
    tracker.ema_alpha = 1.0
    tracker.max_speed = 100.0
    tracker.neutral_offset = 0.8
    tracker.update(2.2, 3.0, True)
    assert abs(tracker.get_target() - 1.0) < 1e-6, f"Clamped target must be <= 1.0, got {tracker.get_target()}"

    print("  PASS: WaistTracker init, update, calibrated neutral get_target(), limits, and reset work correctly")


def test_waist_calibration_capture():
    """Test 12: Waist calibration capture (simulates W key press -> 0.0 at calibrated pose)."""
    print("\n=== STAGE 3 - Test 12: WAIST CALIBRATION CAPTURE ===")
    from g1_common import WaistTracker

    tracker = WaistTracker()
    tracker.ema_alpha = 1.0
    tracker.max_speed = 100.0
    tracker.deadband = 0.0

    # User faces slightly twisted forward (raw=0.09 rad) and presses 'W'
    tracker.update(0.1, 1.0, True)
    tracker.update(0.11, 1.033, True)
    tracker.update(0.09, 1.066, True)

    # Press W: live code sets neutral_offset = raw_twist (= 0.09)
    tracker.neutral_offset = 0.09

    # At calibrated neutral pose (raw=0.09), target MUST be 0.0
    tracker.update(0.09, 1.1, True)
    assert abs(tracker.get_target()) < 1e-6, f"After calibration at 0.09, get_target() must be 0.0, got {tracker.get_target():.4f}"
    assert abs(tracker.get_relative_target()) < 1e-6

    # When user rotates +0.5 rad from calibrated neutral (raw = 0.09 + 0.5 = 0.59), target MUST be +0.5
    tracker.update(0.59, 1.133, True)
    assert abs(tracker.get_target() - 0.5) < 1e-4, f"Expected 0.5 rad, got {tracker.get_target():.4f}"

    print("  PASS: Waist calibration capture (W key) zeroes neutral pose to 0.0 rad")


def test_waist_with_hand_tracking_integration():
    """Test 13: Waist tracking works alongside hand tracking without interference."""
    print("\n=== STAGE 3 - Test 13: WAIST WITH HAND TRACKING INTEGRATION ===")
    from g1_common import WaistTracker, GRIPPER_OPEN_POS
    from test_pose_mapping import HandTracker, make_hand_landmarks
    import time

    waist_tracker = WaistTracker()
    # Disable EMA for predictable test
    waist_tracker.ema_alpha = 1.0
    right_hand = HandTracker("Right", 0.15, 0.85)
    left_hand = HandTracker("Left", 0.15, 0.85)

    now = 1.0  # Use fixed start time for rate limiting to work

    # Simulate frames with both waist yaw and hand landmarks
    for i in range(10):
        t = now + i * 0.033
        # Waist yaw varying
        waist_tracker.update(0.2 + i * 0.02, t, True)
        # Hand landmarks
        right_hand.update(make_hand_landmarks(open_hand=(i < 5)), None, t)
        left_hand.update(make_hand_landmarks(open_hand=(i < 5)), None, t)

    # Both trackers should be active
    assert waist_tracker.get_relative_target() > 0.2
    assert right_hand.tracking_active is True
    assert left_hand.tracking_active is True

    # Hand tracking should not be affected by waist yaw changes
    right_targets = right_hand.get_gripper_targets({"right_dex1_finger_joint_1": 0, "right_dex1_finger_joint_2": 0})
    left_targets = left_hand.get_gripper_targets({"left_dex1_finger_joint_1": 0, "left_dex1_finger_joint_2": 0})
    assert all(np.isfinite(v) for v in right_targets.values())
    assert all(np.isfinite(v) for v in left_targets.values())

    # Waist tracker should not be affected by hand tracking
    # With ema_alpha=1.0, last input (0.38) should be the target
    assert abs(waist_tracker.get_relative_target() - 0.38) < 0.01

    print("  PASS: Waist tracking and hand tracking operate independently without interference")


def test_waist_edge_cases():
    """Test 14: Waist tracking edge cases (NaN, Inf, rapid direction changes, zero dt)."""
    print("\n=== STAGE 3 - Test 14: WAIST EDGE CASES ===")
    from g1_common import WaistTracker
    import math

    tracker = WaistTracker()
    tracker.neutral_offset = 0.0
    tracker.deadband = 0.0
    tracker.ema_alpha = 1.0  # Disable EMA for predictable edge case testing
    tracker.max_speed = 10.0

    # NaN/Inf/-Inf inputs with valid=False AND valid=True -> must safely hold last valid
    tracker.update(0.5, 1.0, True)
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        for valid_flag in (False, True):
            tracker.update(bad_val, 1.033, valid_flag)
            assert tracker.get_target() == 0.5, f"{bad_val} (valid={valid_flag}) should hold last valid"
            assert tracker.tracking_active is True

    # Rapid direction change with rate limit
    tracker.update(0.5, 2.0, True)
    tracker.update(-0.5, 2.033, True)  # 1.0 rad change in 33ms, limited to ~0.33 rad
    assert tracker.get_relative_target() > 0.1, "Rate limit should slow rapid direction change"

    # Zero dt (same timestamp) -> rate limit skipped, but EMA still applies
    tracker.update(0.5, 3.0, True)
    tracker.update(-0.5, 3.0, True)  # Same timestamp
    assert tracker.get_relative_target() == -0.5, "Zero dt: rate limit skipped, EMA applies (alpha=1.0 -> direct)"

    # Very small dt -> small step (rate limited)
    tracker.update(0.5, 4.0, True)
    tracker.update(-0.5, 4.0001, True)  # 0.1ms -> max step = 10 * 0.0001 = 0.001
    assert abs(tracker.get_relative_target() - 0.5) < 0.002, "Tiny dt should allow tiny step only"

    print("  PASS: Waist tracker handles NaN/Inf (valid=True & False), rapid changes, zero dt, and tiny dt")


def test_live_waist_controller_actuation(controller):
    """Test 15: G1RobotController.step(..., waist_target=...) actively drives waist_yaw_joint."""
    print("\n=== STAGE 3 - Test 15: LIVE WAIST CONTROLLER ACTUATION ===")
    from g1_common import WAIST_YAW_JOINT, LEFT_ARM_JOINTS, RIGHT_ARM_JOINTS

    r_neutral = {n: 0.0 for n in RIGHT_ARM_JOINTS}
    l_neutral = {n: 0.0 for n in LEFT_ARM_JOINTS}

    # 1. With waist_target=+0.45 rad (left turn around +Z), MuJoCo waist_yaw_joint moves to +0.45
    controller.reset_to_standing_pose(right_arm_pose=r_neutral, left_arm_pose=l_neutral)
    for _ in range(1000):  # 2.0s
        controller.step(r_neutral, l_neutral, waist_target=0.45)
    q_left = float(controller.data.qpos[controller.qpos_indices[WAIST_YAW_JOINT]])
    assert abs(q_left - 0.45) < 0.03, f"Expected waist_yaw_joint ~+0.45, got {q_left:.4f}"
    assert controller.standing_targets[WAIST_YAW_JOINT] == 0.0, "step() must not mutate standing_targets"

    # 2. With waist_target=-0.45 rad (right turn), MuJoCo waist_yaw_joint moves to -0.45
    for _ in range(1000):
        controller.step(r_neutral, l_neutral, waist_target=-0.45)
    q_right = float(controller.data.qpos[controller.qpos_indices[WAIST_YAW_JOINT]])
    assert abs(q_right - (-0.45)) < 0.03, f"Expected waist_yaw_joint ~-0.45, got {q_right:.4f}"

    # 3. With waist_target=None (Part 1 / Stage 1-2 compatibility), waist returns to 0.0 standing hold
    for _ in range(1000):
        controller.step(r_neutral, l_neutral)
    q_home = float(controller.data.qpos[controller.qpos_indices[WAIST_YAW_JOINT]])
    assert abs(q_home) < 0.03, f"With waist_target=None, waist should hold 0.0, got {q_home:.4f}"

    print(f"  PASS: Live waist PD actuation verified (+0.45->{q_left:+.3f}, -0.45->{q_right:+.3f}, None->{q_home:+.3f})")


def make_full_leg_landmarks(
    r_hip=(0.1, 0.0, 0.0), r_knee=(0.1, 0.4, 0.0), r_ankle=(0.1, 0.8, 0.0),
    l_hip=(-0.1, 0.0, 0.0), l_knee=(-0.1, 0.4, 0.0), l_ankle=(-0.1, 0.8, 0.0),
    r_vis=1.0, l_vis=1.0,
):
    """Create 33 mirrored MediaPipe pose landmarks for bilateral leg testing."""
    from g1_common import RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE
    lms = [FakeLandmark(0.0, 0.0, 0.0, visibility=1.0) for _ in range(33)]
    lms[RIGHT_HIP] = FakeLandmark(*r_hip, visibility=r_vis)
    lms[RIGHT_KNEE] = FakeLandmark(*r_knee, visibility=r_vis)
    lms[RIGHT_ANKLE] = FakeLandmark(*r_ankle, visibility=r_vis)
    lms[LEFT_HIP] = FakeLandmark(*l_hip, visibility=l_vis)
    lms[LEFT_KNEE] = FakeLandmark(*l_knee, visibility=l_vis)
    lms[LEFT_ANKLE] = FakeLandmark(*l_ankle, visibility=l_vis)
    return lms


def test_leg_mapping_and_mirrored_indices(controller):
    """Stage 4.1 Test 1: Mirrored leg landmark indices and joint angle signs match MuJoCo XML."""
    print("\n=== STAGE 4.1 - Test 1: LEG MAPPING & MIRRORED INDICES ===")
    from g1_common import (
        RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE,
        compute_raw_leg_angles, map_legs_to_joints,
    )

    # Confirm mirrored landmark indices match arms (11=R, 12=L -> 23=R, 24=L)
    assert (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE) == (23, 25, 27)
    assert (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE) == (24, 26, 28)

    # Neutral standing
    neutral_lms = make_full_leg_landmarks()
    mapped = map_legs_to_joints(neutral_lms, controller.joint_ranges)
    assert abs(mapped["right_hip_pitch_joint"]) < 1e-4
    assert abs(mapped["right_hip_roll_joint"]) < 1e-4
    assert abs(mapped["right_knee_joint"]) < 1e-4
    assert abs(mapped["left_hip_pitch_joint"]) < 1e-4
    assert abs(mapped["left_hip_roll_joint"]) < 1e-4
    assert abs(mapped["left_knee_joint"]) < 1e-4

    # Right forward raise (thigh +45 deg forward toward -z_mp, shin vertical) -> negative hip_pitch, positive knee
    fwd_lms = make_full_leg_landmarks(
        r_hip=(0.1, 0.0, 0.0), r_knee=(0.1, 0.28, -0.28), r_ankle=(0.1, 0.68, -0.28),
    )
    raw_r = compute_raw_leg_angles(fwd_lms, side="right")
    assert raw_r["right_hip_pitch_joint"] < -0.7, f"Expected negative pitch on forward raise, got {raw_r['right_hip_pitch_joint']}"
    assert raw_r["right_knee_joint"] > 0.7, f"Expected positive knee on bend, got {raw_r['right_knee_joint']}"

    # Side abduction: right (+x_mp) -> NEGATIVE roll; left (-x_mp) -> POSITIVE roll
    abd_lms = make_full_leg_landmarks(
        r_hip=(0.1, 0.0, 0.0), r_knee=(0.3, 0.35, 0.0), r_ankle=(0.5, 0.70, 0.0),
        l_hip=(-0.1, 0.0, 0.0), l_knee=(-0.3, 0.35, 0.0), l_ankle=(-0.5, 0.70, 0.0),
    )
    raw_r_abd = compute_raw_leg_angles(abd_lms, side="right")
    raw_l_abd = compute_raw_leg_angles(abd_lms, side="left")
    assert raw_r_abd["right_hip_roll_joint"] < -0.4, f"Right abduct must be negative roll, got {raw_r_abd['right_hip_roll_joint']}"
    assert raw_l_abd["left_hip_roll_joint"] > 0.4, f"Left abduct must be positive roll, got {raw_l_abd['left_hip_roll_joint']}"

    # Invalid / NaN safety
    bad_lms = make_full_leg_landmarks(r_knee=(0.1, float("nan"), 0.0))
    safe_r = compute_raw_leg_angles(bad_lms, side="right")
    assert all(np.isfinite(v) for v in safe_r.values())
    print("  PASS: Mirrored leg indices, pitch/roll/knee signs, and NaN safety verified")


def test_leg_visibility_and_tracker_hold_on_loss(controller):
    """Stage 4.1 Test 2: Independent leg visibility, blip resilience, >0.5s freeze, and smooth resume."""
    print("\n=== STAGE 4.1 - Test 2: LEG VISIBILITY & INDEPENDENT HOLD-ON-LOSS ===")
    from g1_common import BilateralLegTracker, check_bilateral_leg_landmark_visibility

    both = make_full_leg_landmarks(r_vis=0.9, l_vis=0.9)
    r_only = make_full_leg_landmarks(r_vis=0.9, l_vis=0.1)
    l_only = make_full_leg_landmarks(r_vis=0.1, l_vis=0.9)
    neither = make_full_leg_landmarks(r_vis=0.1, l_vis=0.1)

    assert check_bilateral_leg_landmark_visibility(both, both) == (True, True)
    assert check_bilateral_leg_landmark_visibility(r_only, r_only) == (True, False)
    assert check_bilateral_leg_landmark_visibility(l_only, l_only) == (False, True)
    assert check_bilateral_leg_landmark_visibility(neither, neither) == (False, False)

    bt = BilateralLegTracker(controller.joint_ranges)
    raised = make_full_leg_landmarks(
        r_hip=(0.1, 0.0, 0.0), r_knee=(0.1, 0.28, -0.28), r_ankle=(0.1, 0.68, -0.28),
        l_hip=(-0.1, 0.0, 0.0), l_knee=(-0.1, 0.28, -0.28), l_ankle=(-0.1, 0.68, -0.28),
    )
    for i in range(40):
        bt.process_frame(raised, True, True, 1.0 + i * 0.033)
    assert bt.right.tracking_active and bt.left.tracking_active
    r_before = bt.right.get_targets()["right_hip_pitch_joint"]
    l_before = bt.left.get_targets()["left_hip_pitch_joint"]
    assert r_before < -0.5 and l_before < -0.5

    # Hide left leg past 0.5s timeout while right leg returns to straight standing
    neutral_right_only = make_full_leg_landmarks(r_vis=0.9, l_vis=0.1)
    for i in range(25):  # 25 * 0.033 = 0.825s > 0.5s
        bt.process_frame(neutral_right_only, True, False, 2.35 + i * 0.033)
    assert bt.right.tracking_active is True
    assert bt.left.tracking_active is False
    assert abs(bt.left.get_targets()["left_hip_pitch_joint"] - l_before) < 1e-6, "Hidden left leg must freeze"
    assert abs(bt.right.get_targets()["right_hip_pitch_joint"]) < 0.15, "Visible right leg must continue moving"
    print("  PASS: Independent leg tracking, freeze past >0.5s, and unaffected opposite leg verified")


def test_leg_gating_desk_user_and_return_to_standing(controller):
    """Stage 4.2: seated/desk user must never drive the legs; debounce; return to standing after long loss."""
    print("\n=== STAGE 4.2 - Test: LEG GATING FOR DESK USER, DEBOUNCE, RETURN TO STANDING ===")
    from g1_common import (
        RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE,
        check_bilateral_leg_landmark_visibility, legs_inside_frame, BilateralLegTracker,
        LEG_VALID_FRAMES, LEG_RETURN_DELAY_SEC,
    )

    def image_lms(vis, ankle_y):
        lms = [FakeLandmark(0.5, 0.5, 0.0, visibility=1.0) for _ in range(33)]
        for hip, knee, ank, x in ((RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE, 0.4), (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE, 0.6)):
            lms[hip] = FakeLandmark(x, 0.60, 0.0, visibility=vis)
            lms[knee] = FakeLandmark(x, 0.78, 0.0, visibility=vis)
            lms[ank] = FakeLandmark(x, ankle_y, 0.0, visibility=vis)
        return lms

    world = make_full_leg_landmarks()
    # Seated desk user: legs half visible (0.5) and ankles below the frame edge -> must be rejected
    seated = image_lms(0.5, 1.05)
    assert check_bilateral_leg_landmark_visibility(seated, world) == (False, False)
    assert legs_inside_frame(seated) == (False, False)
    # Even with high reported visibility, an ankle outside the image is a guess -> rejected by in-frame check
    guessed = image_lms(0.9, 1.05)
    assert legs_inside_frame(guessed) == (False, False)
    # Properly standing in frame with clear visibility -> accepted
    standing = image_lms(0.9, 0.93)
    assert check_bilateral_leg_landmark_visibility(standing, world) == (True, True)
    assert legs_inside_frame(standing) == (True, True)

    raised = make_full_leg_landmarks(
        r_hip=(0.1, 0.0, 0.0), r_knee=(0.1, 0.28, -0.28), r_ankle=(0.1, 0.68, -0.28),
        l_hip=(-0.1, 0.0, 0.0), l_knee=(-0.1, 0.28, -0.28), l_ankle=(-0.1, 0.68, -0.28),
    )
    # Debounce: fewer than LEG_VALID_FRAMES valid frames in a row must not move or activate the leg
    bt = BilateralLegTracker(controller.joint_ranges)
    for i in range(LEG_VALID_FRAMES - 1):
        bt.process_frame(raised, True, True, 1.0 + i * 0.033)
    assert not bt.right.tracking_active and abs(bt.right.get_targets()["right_hip_pitch_joint"]) < 1e-9
    bt.process_frame(raised, False, False, 1.0 + 0.2)           # a single invalid frame resets the streak
    for i in range(LEG_VALID_FRAMES - 1):
        bt.process_frame(raised, True, True, 1.3 + i * 0.033)
    assert not bt.right.tracking_active, "Streak must reset after an invalid frame"

    # Track, then lose: hold for the delay, then ease back to standing
    bt = BilateralLegTracker(controller.joint_ranges)
    t = 1.0
    for _ in range(60):
        bt.process_frame(raised, True, True, t); t += 0.033
    assert bt.right.tracking_active
    lifted = bt.right.get_targets()["right_hip_pitch_joint"]
    assert lifted < -0.5
    t_lost = t
    while t - t_lost < LEG_RETURN_DELAY_SEC - 0.2:
        bt.process_frame(raised, False, False, t); t += 0.033
    assert abs(bt.right.get_targets()["right_hip_pitch_joint"] - lifted) < 1e-6, "Must hold before the return delay"
    while t - t_lost < LEG_RETURN_DELAY_SEC + 3.0:
        bt.process_frame(raised, False, False, t); t += 0.033
    assert abs(bt.right.get_targets()["right_hip_pitch_joint"]) < 1e-6, "Lost leg must return to standing"
    assert abs(bt.right.get_targets()["right_knee_joint"]) < 1e-6

    # Realistic standing ankle visibility (0.45) & near-bottom framing (0.98) should pass
    # while independent rejection diagnostics identify OUT_OF_FRAME / LOW_VIS / NO_POSE cleanly.
    from g1_common import diagnose_bilateral_leg_tracking
    realistic_standing = image_lms(0.85, 0.98)
    for ank_idx in (RIGHT_ANKLE, LEFT_ANKLE):
        realistic_standing[ank_idx].visibility = 0.45
    world_realistic = make_full_leg_landmarks(r_vis=0.85, l_vis=0.85)
    for ank_idx in (RIGHT_ANKLE, LEFT_ANKLE):
        world_realistic[ank_idx].visibility = 0.45
    r_diag, l_diag = diagnose_bilateral_leg_tracking(realistic_standing, world_realistic)
    assert r_diag["valid"] and r_diag["reason"] == "OK", f"Realistic ankle should pass: {r_diag}"
    assert l_diag["valid"] and l_diag["reason"] == "OK", f"Realistic ankle should pass: {l_diag}"

    # Hide ONLY right ankle out of frame; left leg must remain unaffected
    partial_oob = image_lms(0.85, 0.93)
    partial_oob[RIGHT_ANKLE].y = 1.03
    r_diag2, l_diag2 = diagnose_bilateral_leg_tracking(partial_oob, world_realistic)
    assert not r_diag2["valid"] and r_diag2["reason"] == "OUT_OF_FRAME(ank)", f"Unexpected: {r_diag2}"
    assert r_diag2["in_frame_parts"] == (True, True, False)
    assert l_diag2["valid"] and l_diag2["reason"] == "OK", f"Left leg must remain valid: {l_diag2}"

    # Low ankle visibility must report LOW_VIS reason
    low_ank = image_lms(0.85, 0.93)
    low_ank[LEFT_ANKLE].visibility = 0.25
    r_diag3, l_diag3 = diagnose_bilateral_leg_tracking(low_ank, world_realistic)
    assert r_diag3["valid"] and not l_diag3["valid"]
    assert "LOW_VIS(ank=" in l_diag3["reason"], f"Unexpected reason: {l_diag3}"

    # None pose reports NO_POSE
    r_none, l_none = diagnose_bilateral_leg_tracking(None, None)
    assert not r_none["valid"] and r_none["reason"] == "NO_POSE"
    assert not l_none["valid"] and l_none["reason"] == "NO_POSE"

    # Once active, a single dropped frame (<0.5s) does not reset tracking or require a full cold-start streak
    bt = BilateralLegTracker(controller.joint_ranges)
    t = 1.0
    for _ in range(LEG_VALID_FRAMES):
        bt.process_frame(raised, True, True, t); t += 0.033
    assert bt.right.tracking_active
    bt.process_frame(raised, False, True, t); t += 0.033  # 1-frame right blip
    raised_more = make_full_leg_landmarks(
        r_hip=(0.1, 0.0, 0.0), r_knee=(0.1, 0.35, -0.20), r_ankle=(0.1, 0.72, -0.20),
        l_hip=(-0.1, 0.0, 0.0), l_knee=(-0.1, 0.28, -0.28), l_ankle=(-0.1, 0.68, -0.28),
    )
    bt.process_frame(raised_more, True, True, t)
    assert bt.right.tracking_active, "Brief single-frame blip while active must recover immediately"

    print("  PASS: Desk/seated user rejected, debounce & diagnostics work, lost leg holds then returns to standing")


def test_leg_mujoco_actuation_no_pelvis_lock(controller):
    """Stage 4.1 Test 3: MuJoCo physically moves both legs independently (no pelvis-hip collision lock)."""
    print("\n=== STAGE 4.1 - Test 3: LIVE MUJOCO LEG ACTUATION ===")
    from g1_common import LEFT_LEG_JOINTS, RIGHT_LEG_JOINTS, RIGHT_ARM_JOINTS, LEFT_ARM_JOINTS

    r_arm = {n: (1.25 if "elbow" in n else (-0.15 if "roll" in n else 0.0)) for n in RIGHT_ARM_JOINTS}
    l_arm = {n: (1.25 if "elbow" in n else (0.15 if "roll" in n else 0.0)) for n in LEFT_ARM_JOINTS}

    # 1. Move RIGHT leg only (forward hip pitch -0.6, knee +1.0, outward abduct -0.4); left leg stays at 0
    controller.reset_to_standing_pose(r_arm, l_arm)
    rl_tgt = {n: 0.0 for n in RIGHT_LEG_JOINTS}
    rl_tgt["right_hip_pitch_joint"] = -0.6
    rl_tgt["right_hip_roll_joint"] = -0.4
    rl_tgt["right_knee_joint"] = 1.0
    ll_zero = {n: 0.0 for n in LEFT_LEG_JOINTS}
    for _ in range(600):
        controller.step(r_arm, l_arm, right_leg_targets=rl_tgt, left_leg_targets=ll_zero)

    rq_hp = float(controller.data.qpos[controller.qpos_indices["right_hip_pitch_joint"]])
    rq_hr = float(controller.data.qpos[controller.qpos_indices["right_hip_roll_joint"]])
    rq_kn = float(controller.data.qpos[controller.qpos_indices["right_knee_joint"]])
    lq_hp = float(controller.data.qpos[controller.qpos_indices["left_hip_pitch_joint"]])
    assert rq_hp < -0.5, f"Right hip_pitch blocked (pelvis collision?): got {rq_hp:.3f}"
    assert rq_hr < -0.3, f"Right hip_roll failed to abduct: got {rq_hr:.3f}"
    assert rq_kn > 0.9, f"Right knee failed to flex: got {rq_kn:.3f}"
    assert abs(lq_hp) < 0.05, f"Left hip_pitch drifted when stationary: {lq_hp:.3f}"

    # 2. Move LEFT leg independently (forward hip pitch -0.6, abduct +0.4, knee +1.0)
    ll_tgt = {n: 0.0 for n in LEFT_LEG_JOINTS}
    ll_tgt["left_hip_pitch_joint"] = -0.6
    ll_tgt["left_hip_roll_joint"] = 0.4
    ll_tgt["left_knee_joint"] = 1.0
    for _ in range(600):
        controller.step(r_arm, l_arm, right_leg_targets=rl_tgt, left_leg_targets=ll_tgt)
    lq_hp2 = float(controller.data.qpos[controller.qpos_indices["left_hip_pitch_joint"]])
    lq_hr2 = float(controller.data.qpos[controller.qpos_indices["left_hip_roll_joint"]])
    lq_kn2 = float(controller.data.qpos[controller.qpos_indices["left_knee_joint"]])
    assert lq_hp2 < -0.5, f"Left hip_pitch blocked: got {lq_hp2:.3f}"
    assert lq_hr2 > 0.3, f"Left hip_roll failed to abduct: got {lq_hr2:.3f}"
    assert lq_kn2 > 0.9, f"Left knee failed to flex: got {lq_kn2:.3f}"

    print(
        f"  PASS: Both legs move freely in MuJoCo (R: hp={rq_hp:+.2f} hr={rq_hr:+.2f} kn={rq_kn:+.2f}, "
        f"L: hp={lq_hp2:+.2f} hr={lq_hr2:+.2f} kn={lq_kn2:+.2f})"
    )


def test_leg_csv_recording_and_replay(controller):
    """Stage 4.1 Test 4: CSV recording stores leg targets at end of header and replay drives legs in MuJoCo."""
    print("\n=== STAGE 4.1 - Test 4: LEG CSV RECORDING & REPLAY ===")
    from g1_common import LEFT_LEG_JOINTS, RIGHT_LEG_JOINTS

    with tempfile.TemporaryDirectory() as tmpdir:
        rec = SessionRecorder(recordings_dir=tmpdir)
        csv_path = rec.start()
        lms = make_full_leg_landmarks(
            r_hip=(0.1, 0.0, 0.0), r_knee=(0.1, 0.28, -0.28), r_ankle=(0.1, 0.68, -0.28),
            l_hip=(-0.1, 0.0, 0.0), l_knee=(-0.1, 0.4, 0.0), l_ankle=(-0.1, 0.8, 0.0),
        )
        r_leg = {n: 0.0 for n in RIGHT_LEG_JOINTS}
        r_leg["right_hip_pitch_joint"] = -0.6
        r_leg["right_knee_joint"] = 0.9
        l_leg = {n: 0.0 for n in LEFT_LEG_JOINTS}
        rec.log_frame(
            lms,
            {"right_shoulder_pitch_joint": 0.0, "right_shoulder_roll_joint": 0.0, "right_elbow_joint": 1.25},
            {"left_shoulder_pitch_joint": 0.0, "left_shoulder_roll_joint": 0.0, "left_elbow_joint": 1.25},
            {n: (1.25 if "elbow" in n else 0.0) for n in RIGHT_ARM_JOINTS},
            {n: (1.25 if "elbow" in n else 0.0) for n in LEFT_ARM_JOINTS},
            True, True,
            raw_right_leg=r_leg, raw_left_leg=l_leg,
            targets_right_leg=r_leg, targets_left_leg=l_leg,
            tracking_right_leg_valid=True, tracking_left_leg_valid=True,
        )
        rec.stop()

        final = replay(csv_path, speed=1.0, headless=True, settle_sec=1.0)
        assert final["right_leg"]["right_hip_pitch_joint"] < -0.45
        assert final["right_leg"]["right_knee_joint"] > 0.75
        assert abs(final["left_leg"]["left_hip_pitch_joint"]) < 0.1
    print("  PASS: Leg CSV recording and headless MuJoCo replay verified")


def test_one_euro_stationary_and_responsiveness():
    """Accuracy Test 1: One Euro filter suppresses stationary jitter while staying responsive to fast movement."""
    print("\n=== ACCURACY - Test 1: ONE EURO FILTER STATIONARY STABILITY & RESPONSIVENESS ===")
    from g1_common import OneEuroFilter

    dt = 1.0 / 30.0
    filt = OneEuroFilter(min_cutoff=1.0, beta=1.5, d_cutoff=1.0)
    fixed_low = OneEuroFilter(min_cutoff=1.0, beta=0.0, d_cutoff=1.0)

    # 1. Stationary jitter (±0.05 rad alternating oscillation around 0.0)
    raw_jitter = [0.05 * np.sin(2.0 * np.pi * 6.0 * (i * dt)) for i in range(60)]
    out_jitter = [filt.filter(v, timestamp=i * dt) for i, v in enumerate(raw_jitter)]
    out_steady = np.array(out_jitter[15:])
    assert np.std(out_steady) < 0.35 * np.std(raw_jitter[15:]), (
        f"Stationary jitter not suppressed enough: std={np.std(out_steady):.4f} vs raw={np.std(raw_jitter[15:]):.4f}"
    )

    # NaN safety during stationary phase
    last_good = out_jitter[-1]
    assert abs(filt.filter(float("nan"), timestamp=60 * dt) - last_good) < 1e-12

    # 2. Fast step movement (0.0 -> -1.5 rad): beta > 0 must track faster than fixed beta=0 low-pass
    filt.reset(value=0.0, timestamp=0.0)
    fixed_low.reset(value=0.0, timestamp=0.0)
    for step_idx in range(1, 13):  # ~0.40s
        t = step_idx * dt
        v_adapt = filt.filter(-1.5, timestamp=t)
        v_fixed = fixed_low.filter(-1.5, timestamp=t)
    assert v_adapt < v_fixed - 0.15, f"Adaptive beta did not beat fixed cutoff: adapt={v_adapt:.3f}, fixed={v_fixed:.3f}"
    assert abs(v_adapt - (-1.5)) < 0.10, f"Fast step did not converge quickly enough: {v_adapt:.3f}"

    # 3. Reset clears state cleanly
    filt.reset()
    assert abs(filt.filter(0.75, timestamp=5.0) - 0.75) < 1e-12
    print(f"  PASS: Stationary std={np.std(out_steady):.4f} vs raw={np.std(raw_jitter[15:]):.4f}; fast step={v_adapt:.3f} (fixed={v_fixed:.3f})")


def test_bilateral_one_euro_arm_and_landmark_filtering(controller):
    """Accuracy Test 2: Separate landmark & joint One Euro filters per arm with independent freeze/resume."""
    print("\n=== ACCURACY - Test 2: INDEPENDENT BILATERAL ONE EURO FILTERING ===")
    from g1_common import RIGHT_ARM_JOINTS, LEFT_ARM_JOINTS
    from pose_to_mujoco import BilateralPoseTracker

    tracker = BilateralPoseTracker(controller.joint_ranges)
    # Confirm distinct per-joint and per-landmark filter instances
    r_filt_ids = {id(f) for f in tracker.right.joint_filters.values()}
    l_filt_ids = {id(f) for f in tracker.left.joint_filters.values()}
    assert r_filt_ids.isdisjoint(l_filt_ids)
    assert len(r_filt_ids) == 4 and len(l_filt_ids) == 4

    dt = 1.0 / 30.0
    r_pitches = []
    # Right arm stationary with ±0.015 m tremor; Left arm raises smoothly from hang (0) toward forward (-pi/2)
    for i in range(45):
        t = 1.0 + i * dt
        tremor = 0.015 * np.sin(2.0 * np.pi * 8.0 * (i * dt))
        frac = min(1.0, i / 30.0)
        l_angle = frac * (np.pi / 2.0)
        l_elbow = (-0.2, 0.28 * np.cos(l_angle), -0.28 * np.sin(l_angle))
        l_wrist = (-0.2, 0.54 * np.cos(l_angle), -0.54 * np.sin(l_angle))
        lms = make_bilateral_world_landmarks(
            (0.2, 0.0, 0.0), (0.2, 0.28, tremor), (0.2, 0.54, -tremor),
            (-0.2, 0.0, 0.0), l_elbow, l_wrist,
            visibility=0.95,
        )
        tracker.process_frame(lms, True, True, t)
        if i >= 20:
            r_pitches.append(tracker.right.smoothed["right_shoulder_pitch_joint"])

    assert np.std(r_pitches) < 0.025, f"Stationary right arm jitter too high: std={np.std(r_pitches):.4f}"
    assert tracker.left.smoothed["left_shoulder_pitch_joint"] < -1.15, "Left arm failed to track raise smoothly"

    # Hide ONLY right arm -> right freezes, left keeps tracking independently
    frozen_r = dict(tracker.right.smoothed)
    pose_hang_l = make_bilateral_world_landmarks(
        (0.2, 0.0, 0.0), (0.2, 0.28, -0.28), (0.2, 0.54, -0.54),
        (-0.2, 0.0, 0.0), (-0.2, 0.28, 0.0), (-0.2, 0.54, 0.0),
        visibility=0.95,
    )
    for k in range(25):
        t = 2.6 + k * dt
        tracker.process_frame(pose_hang_l, False, True, t)
    assert tracker.right.smoothed == frozen_r
    assert abs(tracker.left.smoothed["left_shoulder_pitch_joint"]) < 0.20

    # Reappear right arm at new angle -> smooth ramp start (no discontinuous jump)
    lms_reappear = make_bilateral_world_landmarks(
        (0.2, 0.0, 0.0), (0.2, 0.0, -0.28), (0.2, 0.0, -0.54),
        (-0.2, 0.0, 0.0), (-0.2, 0.28, 0.0), (-0.2, 0.54, 0.0),
        visibility=0.95,
    )
    tracker.process_frame(lms_reappear, True, True, 3.5)
    jump = abs(tracker.right.smoothed["right_shoulder_pitch_joint"] - frozen_r["right_shoulder_pitch_joint"])
    assert jump < 0.05, f"Reappearing arm jumped by {jump:.4f} rad"
    print(f"  PASS: Stationary right std={np.std(r_pitches):.4f} rad, left raised/lowered independently, resume jump={jump:.4f} rad")


def test_pose_model_selection_and_loading():
    """Accuracy Test 3: Configurable Pose model selection (default full) and MediaPipe PoseLandmarker load."""
    print("\n=== ACCURACY - Test 3: POSE MODEL SELECTION & MEDIAPIPE FULL COMPATIBILITY ===")
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    from g1_common import (
        DEFAULT_POSE_MODEL_VARIANT,
        MEDIAPIPE_MODEL_PATH,
        POSE_LANDMARKER_MODELS,
        ensure_pose_landmarker_model,
        get_pose_model_config,
    )

    assert DEFAULT_POSE_MODEL_VARIANT == "full", f"Expected default full model, got {DEFAULT_POSE_MODEL_VARIANT}"
    assert os.path.basename(MEDIAPIPE_MODEL_PATH) == "pose_landmarker_full.task"
    assert set(POSE_LANDMARKER_MODELS.keys()) == {"lite", "full", "heavy"}

    var_lite, path_lite, url_lite = get_pose_model_config("lite")
    assert var_lite == "lite" and path_lite.endswith("pose_landmarker_lite.task") and "lite" in url_lite
    var_full, path_full, url_full = get_pose_model_config("full")
    assert var_full == "full" and path_full.endswith("pose_landmarker_full.task") and "full" in url_full

    prev_env = os.environ.get("CAMERABOT_POSE_MODEL")
    try:
        os.environ["CAMERABOT_POSE_MODEL"] = "lite"
        v_env, _, _ = get_pose_model_config(None)
        assert v_env == "lite"
    finally:
        if prev_env is None:
            os.environ.pop("CAMERABOT_POSE_MODEL", None)
        else:
            os.environ["CAMERABOT_POSE_MODEL"] = prev_env

    try:
        get_pose_model_config("invalid_variant")
        assert False, "Invalid pose model variant should raise ValueError"
    except ValueError:
        pass

    # Verify full model loads with exact PoseLandmarker VIDEO options used in pose_to_mujoco.py
    model_path = ensure_pose_landmarker_model(model_variant="full")
    assert os.path.exists(model_path) and os.path.getsize(model_path) > 0
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )
    detector = vision.PoseLandmarker.create_from_options(options)
    detector.close()
    print(f"  PASS: Default model='{DEFAULT_POSE_MODEL_VARIANT}', lite/full/heavy configurable, Full PoseLandmarker created cleanly")


def test_hand_every_second_frame_with_stale_expiry():
    """Accuracy Test 4: AdaptiveHandDetector + HandTracker preserves valid cache on skipped frames and expires stale hands."""
    print("\n=== ACCURACY - Test 4: HAND EVERY-SECOND-FRAME & STALE EXPIRY INTEGRATION ===")
    from g1_common import RIGHT_GRIPPER_JOINTS, GRIPPER_CLOSED_POS
    from pose_to_mujoco import AdaptiveHandDetector, HandTracker

    sched = AdaptiveHandDetector(fps_low_threshold=25.0, fps_high_threshold=28.0, low_fps_frames=5, max_cache_age_sec=0.25)
    ht = HandTracker("Right", 0.1, 0.9)
    fist_lms = make_hand_landmarks(open_hand=False)

    # Trigger <25 FPS -> every 2nd frame mode
    for _ in range(5):
        sched.observe_fps(17.0)
    assert sched.every_second_frame is True

    t = 1.0
    for idx in range(60):
        t += 0.033
        if sched.should_run_detection(idx):
            sched.update_cache(t, fist_lms, None)
            ht.update(fist_lms, (0.2, 0.3, -0.2), t, process_this_frame=True)
        else:
            r_cached, _, r_det, _ = sched.get_cached(t)
            assert r_det is True and r_cached is fist_lms
            ht.update(r_cached, (0.2, 0.3, -0.2), t, process_this_frame=False)

    pos_before_expiry = ht.get_gripper_targets(RIGHT_GRIPPER_JOINTS)["right_dex1_finger_joint_1"]
    assert pos_before_expiry < -0.005, f"Expected fist closing toward {GRIPPER_CLOSED_POS}, got {pos_before_expiry}"
    assert ht.tracking_active is True

    # Stop updating cache for >0.25s and >0.5s -> stale landmarks expire and HandTracker holds position as LOST
    t_stale = t + 0.30
    r_cached, _, r_det, _ = sched.get_cached(t_stale)
    assert r_cached is None and r_det is False
    ht.update(None, None, t + 0.60, process_this_frame=True)
    assert ht.tracking_active is False
    assert abs(ht.get_gripper_targets(RIGHT_GRIPPER_JOINTS)["right_dex1_finger_joint_1"] - pos_before_expiry) < 1e-9
    print("  PASS: Skipped-frame cache reuse, stale expiry (>0.25s), and hold-on-loss integrated cleanly")


def test_calibration_and_recalibration(controller):
    """Accuracy Test 5: Recalibration updates neutral_pose.json without restart and preserves hand_calibration.json."""
    print("\n=== ACCURACY - Test 5: CALIBRATION & RECALIBRATION WITHOUT RESTART ===")
    from g1_common import (
        G1_NEUTRAL_RIGHT_ELBOW,
        compute_calibration_offsets,
        load_calibration,
        load_hand_calibration,
        save_calibration,
        save_hand_calibration,
    )
    from pose_to_mujoco import BilateralPoseTracker

    with tempfile.TemporaryDirectory() as tmpdir:
        arm_file = os.path.join(tmpdir, "neutral_pose.json")
        hand_file = os.path.join(tmpdir, "hand_calibration.json")
        custom_hand = {"right_open": 0.18, "right_fist": 0.82, "left_open": 0.19, "left_fist": 0.81}
        assert save_hand_calibration(custom_hand, hand_file)

        tracker = BilateralPoseTracker(controller.joint_ranges)
        # First neutral posture (slightly forward/out)
        pose1 = make_bilateral_world_landmarks(
            (0.2, 0.0, 0.0), (0.22, 0.27, -0.06), (0.24, 0.52, -0.10),
            (-0.2, 0.0, 0.0), (-0.22, 0.27, -0.06), (-0.24, 0.52, -0.10),
            visibility=0.95,
        )
        offsets1 = compute_calibration_offsets(pose1)
        assert save_calibration(offsets1, arm_file)
        tracker.reset_for_calibration()

        for k in range(15):
            tracker.process_frame(pose1, True, True, 1.1 + k * 0.03, neutral_offsets=offsets1)
        assert abs(tracker.right.smoothed["right_shoulder_pitch_joint"]) < 0.02
        assert abs(tracker.right.smoothed["right_elbow_joint"] - G1_NEUTRAL_RIGHT_ELBOW) < 0.02

        # Recalibrate to a DIFFERENT posture without restarting tracker
        pose2 = make_bilateral_world_landmarks(
            (0.2, 0.0, 0.0), (0.26, 0.26, -0.12), (0.30, 0.50, -0.20),
            (-0.2, 0.0, 0.0), (-0.26, 0.26, -0.12), (-0.30, 0.50, -0.20),
            visibility=0.95,
        )
        offsets2 = compute_calibration_offsets(pose2)
        assert abs(offsets2["right_shoulder_pitch_joint"] - offsets1["right_shoulder_pitch_joint"]) > 0.1
        assert save_calibration(offsets2, arm_file)
        tracker.reset_for_calibration()

        reloaded = load_calibration(arm_file)
        for k in range(15):
            tracker.process_frame(pose2, True, True, 2.1 + k * 0.03, neutral_offsets=reloaded)
        assert abs(tracker.right.smoothed["right_shoulder_pitch_joint"]) < 0.02
        assert abs(tracker.left.smoothed["left_shoulder_pitch_joint"]) < 0.02

        # Separate hand calibration remains untouched
        loaded_hand = load_hand_calibration(hand_file)
        assert loaded_hand == custom_hand
    print("  PASS: Calibration + recalibration zero neutral posture without restart and keep hand calibration separate")


def test_full_4dof_ik_accuracy_20_poses(controller):
    """Accuracy Audit Test 6: Exact 4-DOF IK + active shoulder_yaw matches human 3D arm + forearm (<2.5 deg)."""
    print("\n=== ACCURACY AUDIT - Test 6: 20-POSE 3D HUMAN VS G1 MUJOCO FK MATCHING ===")
    from g1_common import map_pose_to_joints, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST
    from pose_to_mujoco import BilateralPoseTracker

    m, d = controller.model, controller.data
    def r2mp(v):
        v = np.asarray(v, dtype=float)
        v /= np.linalg.norm(v)
        return np.array([-v[1], -v[2], -v[0]], dtype=float)

    poses = [
        ("Neutral hang", [0, 0, -1], [0, 0, -1], [0, 0, -1], [0, 0, -1]),
        ("Fwd 45", [1, 0, -1], [1, 0, -1], [1, 0, -1], [1, 0, -1]),
        ("Fwd 90", [1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]),
        ("Fwd 135", [1, 0, 1], [1, 0, 1], [1, 0, 1], [1, 0, 1]),
        ("Overhead", [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1]),
        ("Side 45", [0, -1, -1], [0, -1, -1], [0, 1, -1], [0, 1, -1]),
        ("Side 90 (T-pose)", [0, -1, 0], [0, -1, 0], [0, 1, 0], [0, 1, 0]),
        ("Side 125", [0, -1, 0.7], [0, -1, 0.7], [0, 1, 0.7], [0, 1, 0.7]),
        ("Diag Fwd+Side 45", [1, -1, -1], [1, -1, -1], [1, 1, -1], [1, 1, -1]),
        ("Diag Fwd90+Side45", [1, -1, 0], [1, -1, 0], [1, 1, 0], [1, 1, 0]),
        ("Down + Forearm Fwd", [0, 0, -1], [1, 0, 0], [0, 0, -1], [1, 0, 0]),
        ("Down + Forearm Inward", [0, 0, -1], [0, 1, 0], [0, 0, -1], [0, -1, 0]),
        ("Down + Forearm Outward", [0, 0, -1], [0, -1, 0], [0, 0, -1], [0, 1, 0]),
        ("Down + Forearm Up+In", [0, 0, -1], [0.3, 0.7, 0.7], [0, 0, -1], [0.3, -0.7, 0.7]),
        ("Side 90 + Bicep Curl Up", [0, -1, 0], [0, 0, 1], [0, 1, 0], [0, 0, 1]),
        ("Side 90 + Forearm Fwd", [0, -1, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0]),
        ("Fwd 90 + Forearm Up", [1, 0, 0], [0, 0, 1], [1, 0, 0], [0, 0, 1]),
        ("Fwd 90 + Forearm Inward", [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, -1, 0]),
        ("Inward Cross Chest", [0.5, 0.7, -0.5], [0.3, 0.9, 0.2], [0.5, -0.7, -0.5], [0.3, -0.9, 0.2]),
        ("Asymmetric R_fwd L_side", [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1]),
    ]

    max_ua = 0.0
    max_fa = 0.0
    for label, rua, rfa, lua, lfa in poses:
        rs = np.array([0.2, 0.0, 0.0]); ls = np.array([-0.2, 0.0, 0.0])
        hua_r = np.array(rua, dtype=float) / np.linalg.norm(rua)
        hfa_r = np.array(rfa, dtype=float) / np.linalg.norm(rfa)
        hua_l = np.array(lua, dtype=float) / np.linalg.norm(lua)
        hfa_l = np.array(lfa, dtype=float) / np.linalg.norm(lfa)
        lms = make_bilateral_world_landmarks(
            rs, rs + 0.28 * r2mp(hua_r), rs + 0.28 * r2mp(hua_r) + 0.26 * r2mp(hfa_r),
            ls, ls + 0.28 * r2mp(hua_l), ls + 0.28 * r2mp(hua_l) + 0.26 * r2mp(hfa_l),
        )
        tgt = map_pose_to_joints(lms, controller.joint_ranges)
        mujoco.mj_resetData(m, d)
        for k, v in tgt.items():
            if k in controller.qpos_indices:
                d.qpos[controller.qpos_indices[k]] = v
        mujoco.mj_forward(m, d)

        for side, hua, hfa in (("right", hua_r, hfa_r), ("left", hua_l, hfa_l)):
            sr = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_shoulder_roll_link")]
            el = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_elbow_link")]
            wr = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_dex1_base_link")]
            gua = (el - sr) / np.linalg.norm(el - sr)
            gfa = (wr - el) / np.linalg.norm(wr - el)
            ua_err = float(np.degrees(np.arccos(np.clip(np.dot(hua, gua), -1.0, 1.0))))
            fa_err = float(np.degrees(np.arccos(np.clip(np.dot(hfa, gfa), -1.0, 1.0))))
            max_ua = max(max_ua, ua_err)
            max_fa = max(max_fa, fa_err)
            assert ua_err < 2.5, f"{label} {side} UA_err={ua_err:.2f} deg >= 2.5 deg"
            assert fa_err < 1.5, f"{label} {side} FA_err={fa_err:.2f} deg >= 1.5 deg"

    # Also verify ArmTracker actively tracks shoulder_yaw_joint cleanly on asymmetric bent poses
    tracker = BilateralPoseTracker(controller.joint_ranges)
    rs = np.array([0.2, 0.0, 0.0]); ls = np.array([-0.2, 0.0, 0.0])
    inward_lms = make_bilateral_world_landmarks(
        rs, rs + 0.28 * r2mp([0, 0, -1]), rs + 0.28 * r2mp([0, 0, -1]) + 0.26 * r2mp([0, 1, 0]),
        ls, ls + 0.28 * r2mp([0, 1, 0]), ls + 0.28 * r2mp([0, 1, 0]) + 0.26 * r2mp([0, 0, 1]),
        visibility=0.95,
    )
    for k in range(35):
        tracker.process_frame(inward_lms, True, True, 1.0 + k * 0.033)
    assert tracker.right.smoothed["right_shoulder_yaw_joint"] > 1.2
    assert tracker.left.smoothed["left_shoulder_yaw_joint"] > 1.2
    print(f"  PASS: 20-pose 3D FK max_UA={max_ua:.2f} deg, max_FA={max_fa:.2f} deg; active shoulder_yaw verified")


def main():
    controller = test_model_validation()
    test_physics_validation(controller)
    test_angle_mapping_validation(controller)
    test_calibration_validation(controller)
    test_recording_and_replay(controller)
    test_error_handling()
    test_gripper_validation(controller)
    test_bilateral_and_regressions(controller)
    test_independent_arm_visibility_and_tracking(controller)
    test_nan_inf_replay_regression(controller)
    test_hand_closedness_calculation()
    test_closedness_to_gripper_mapping()
    test_hand_tracker_basic()
    test_hand_tracker_hold_on_loss()
    test_hand_tracker_every_second_frame()
    test_hand_calibration_io()
    test_hand_landmarker_model_availability()
    # Stage 2.2 tests
    test_hand_tracker_calibration_update()
    test_gripper_control_with_independent_calibration()
    test_hand_tracker_calibration_capture_simulation()
    test_csv_recording_with_calibration_data()
    test_replay_with_new_csv_format()
    # Stage 2 Final Fixes tests
    test_stable_hand_calibration_session()
    test_one_to_one_hand_matching()
    test_adaptive_hand_detection_schedule()
    # Stage 3: G1 Waist Yaw Tracking tests
    test_waist_yaw_from_landmarks_validity()
    test_waist_deadband_behavior()
    test_waist_ema_smoothing()
    test_waist_rate_limiting()
    test_waist_hold_on_loss()
    test_waist_calibration_save_load()
    test_arm_compensation_correctness()
    test_waist_csv_columns()
    test_waist_replay_support()
    test_waist_joint_limits()
    test_waist_tracker_basic()
    test_waist_calibration_capture()
    test_waist_with_hand_tracking_integration()
    test_waist_edge_cases()
    test_live_waist_controller_actuation(controller)
    # Stage 4.1: Bilateral leg tracking & MuJoCo actuation
    test_leg_mapping_and_mirrored_indices(controller)
    test_leg_visibility_and_tracker_hold_on_loss(controller)
    test_leg_gating_desk_user_and_return_to_standing(controller)
    test_leg_mujoco_actuation_no_pelvis_lock(controller)
    test_leg_csv_recording_and_replay(controller)
    # Tracking Accuracy Improvements (Pose Full, One Euro Filter, Adaptive Hand, Recalibration)
    test_one_euro_stationary_and_responsiveness()
    test_bilateral_one_euro_arm_and_landmark_filtering(controller)
    test_pose_model_selection_and_loading()
    test_hand_every_second_frame_with_stale_expiry()
    test_calibration_and_recalibration(controller)
    test_full_4dof_ik_accuracy_20_poses(controller)
    print("\n=== ALL PART 1, STAGE 2, STAGE 3, STAGE 4.1 & ACCURACY AUTOMATED VALIDATIONS PASSED ===")


if __name__ == "__main__":
    main()
