"""
Automated validation suite for CameraBot Part 1.
Exercises the actual production modules (g1_common, pose_to_mujoco.SessionRecorder, replay_session):
  A. Model validation (MJCF load, meshes, fixed pelvis, no collapse)
  B. Physics validation (shoulder -1.0 rad, elbow 1.2 rad, torque/joint limits, standing hold)
  C. Angle mapping validation (hanging, forward raise, side raise, partial raise, return to neutral, noise)
  D. Calibration validation (auto-create config/, save/load, invalid JSON resilience)
  E. Recording & headless replay validation
"""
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
    G1_NEUTRAL_RIGHT_ELBOW,
    GRIPPER_CLOSED_POS,
    GRIPPER_OPEN_POS,
    MEDIAPIPE_MODEL_PATH,
    RIGHT_ARM_JOINTS,
    RIGHT_ELBOW,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    SAFE_STANDING_POSE,
    G1RobotController,
    check_landmark_visibility,
    compute_calibration_offsets,
    compute_raw_arm_angles,
    ensure_pose_landmarker_model,
    load_calibration,
    map_pose_to_joints,
    save_calibration,
)
from pose_to_mujoco import SessionRecorder  # noqa: E402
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


def test_model_validation():
    print("\n=== A. MODEL VALIDATION ===")
    controller = G1RobotController()
    m, d = controller.model, controller.data

    floating_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
    assert floating_jid < 0, "floating_base_joint must be removed for fixed-base standing"
    # 25 DOFs: 23 original + 2 gripper (right_dex1_finger_joint_1, right_dex1_finger_joint_2)
    assert m.nq == 25 and m.nv == 25 and m.njnt == 25 and m.nu == 25
    # 33 meshes: 29 original + 4 Dex1 gripper meshes
    assert m.nmesh == 33, f"Expected 33 meshes, got {m.nmesh}"
    assert os.path.exists(MEDIAPIPE_MODEL_PATH), f"Missing MediaPipe model: {MEDIAPIPE_MODEL_PATH}"

    for name in RIGHT_ARM_JOINTS:
        jid = controller.joint_ids[name]
        assert m.jnt_stiffness[jid] == 0.0, f"Unexpected non-zero stiffness on {name}"

    pelvis_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    controller.reset_to_standing_pose()
    p0 = d.xpos[pelvis_bid].copy()
    assert np.allclose(p0, [0.0, 0.0, 0.793], atol=1e-6), f"Unexpected pelvis pos: {p0}"

    neutral_arm = {n: 0.0 for n in RIGHT_ARM_JOINTS}
    for _ in range(500):
        controller.step(neutral_arm)
    p1 = d.xpos[pelvis_bid].copy()
    assert np.allclose(p1, p0, atol=1e-6), f"Pelvis moved: {p0} -> {p1}"
    print(f"  PASS: Fixed pelvis at {np.round(p1, 4)}, 33 meshes loaded, 25 DOFs, stiffness=0")
    return controller


def test_physics_validation(controller):
    print("\n=== B. PHYSICS VALIDATION ===")
    controller.reset_to_standing_pose(right_arm_pose={n: 0.0 for n in RIGHT_ARM_JOINTS})
    targets = {
        "right_shoulder_pitch_joint": -1.0,
        "right_shoulder_roll_joint": 0.0,
        "right_shoulder_yaw_joint": 0.0,
        "right_elbow_joint": 1.2,
        "right_wrist_roll_joint": 0.0,
    }

    max_standing_dev = 0.0
    for _ in range(1500):  # 3.0s
        controller.step(targets)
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
            raw = compute_raw_arm_angles(lm)
            tgt = map_pose_to_joints(lm, controller.joint_ranges)
            rec.log_frame(lm, raw, tgt, tracking_valid=True)
            time.sleep(0.01)
            if idx == 1:
                rec.log_frame(None, None, tgt, tracking_valid=False)
                time.sleep(0.01)
        rec.stop()

        frames = load_recording(csv_path)
        assert len(frames) == 4
        assert frames[1]["tracking_status"] == "TRACKING"
        assert frames[2]["tracking_status"] == "TRACKING_LOST"

        final_pos = replay(csv_path, speed=1.0, headless=True, settle_sec=2.0)
        assert abs(final_pos["right_shoulder_pitch_joint"] - (-np.pi / 2)) < 0.10
        assert abs(final_pos["right_shoulder_yaw_joint"]) < 0.05
        assert abs(final_pos["right_wrist_roll_joint"]) < 0.05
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


def main():
    controller = test_model_validation()
    test_physics_validation(controller)
    test_angle_mapping_validation(controller)
    test_calibration_validation(controller)
    test_recording_and_replay(controller)
    test_error_handling()
    test_gripper_validation(controller)
    print("\n=== ALL PART 1 & GRIPPER AUTOMATED VALIDATIONS PASSED ===")


if __name__ == "__main__":
    main()
