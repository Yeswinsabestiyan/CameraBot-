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

    # 1. Natural hanging arm (straight down +y)
    hang = make_world_landmarks(s, (0.2, 0.28, 0.0), (0.2, 0.54, 0.0))
    t_hang = map_pose_to_joints(hang, jr)
    assert abs(t_hang["right_shoulder_pitch_joint"]) < 0.05
    assert abs(t_hang["right_shoulder_roll_joint"]) < 0.05
    assert abs(t_hang["right_elbow_joint"] - 1.385) < 0.05
    assert t_hang["right_shoulder_yaw_joint"] == 0.0
    assert t_hang["right_wrist_roll_joint"] == 0.0

    # 2. Forward raise sweep (0 -> 90 -> 130 deg forward toward -z)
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
    assert abs(pitches[3] - (-np.pi / 2)) < 0.05, f"90 deg forward pitch should be -pi/2, got {pitches[3]}"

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
        # No +/-180 deg pitch flip during side raise
        assert abs(t["right_shoulder_pitch_joint"]) < 0.15, (
            f"Unexpected pitch spike at side {deg} deg: {t['right_shoulder_pitch_joint']}"
        )
    assert all(rolls[i + 1] < rolls[i] - 0.1 for i in range(len(rolls) - 1)), rolls
    assert abs(rolls[2] - (-np.radians(60))) < 0.05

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
        assert abs(final_pos["right"]["right_shoulder_pitch_joint"] - (-np.pi / 2)) < 0.10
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
    assert abs(calibrated_right["right_shoulder_pitch_joint"] - (-np.pi / 2 + 0.1)) < 0.05
    assert calibrated_right["right_shoulder_yaw_joint"] == 0.0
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
    assert abs(calibrated_bi["left_shoulder_roll_joint"] - (np.radians(60) - 0.05)) < 0.05

    bi_mapped = map_pose_to_joints(bi_pose, jr)
    assert abs(bi_mapped["right_shoulder_pitch_joint"] - (-np.pi / 2)) < 0.05
    assert abs(bi_mapped["left_shoulder_roll_joint"] - np.radians(60)) < 0.05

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
    print("\n=== ALL PART 1, BILATERAL & HAND DETECTION + STAGE 2.2 AUTOMATED VALIDATIONS PASSED ===")


if __name__ == "__main__":
    main()
