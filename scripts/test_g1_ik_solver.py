"""
Comprehensive automated validation suite for G1 6-DOF IK Leg Tracking.

Tests:
  1. IK helper imports & missing-dependency error reporting
  2. Neutral standing pose (FK match for right and left legs)
  3. Left and right knee bending
  4. Left and right leg lifting (forward & sideways abduction)
  5. Forward and backward leg movement (hip_pitch sign verification)
  6. Bilateral squatting (FK convergence & symmetric joint motion)
  7. Asymmetric movement of both legs simultaneously
  8. Joint-limit enforcement (conservative + MJCF ranges, all 6 joints/leg)
  9. Invalid and missing landmarks (None, NaN, Inf, zero-length)
 10. Numerical stability on unreachable / singular targets
 11. IK calibration triggering, saving, loading & invalid-file fallback
 12. Calibrated leg-proportion scaling genuinely altering IK outputs + no jump on live recalibration
 13. Independent left/right tracking (including hidden/NaN opposite leg)
 14. Tracking loss (<0.5s hold, >2s standing return) and smooth recovery
 15. End-to-end MuJoCo G1RobotController integration (all 6 joints per leg)
 16. CSV recording & replay in IK mode (6 joints/leg) and legacy direct compatibility
"""
import builtins
import csv
import json
import os
import sys
import tempfile
from unittest import mock

import numpy as np

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import g1_common  # noqa: E402
from g1_common import (  # noqa: E402
    G1RobotController,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_ANKLE,
    RIGHT_ARM_JOINTS,
    LEFT_ARM_JOINTS,
    RIGHT_LEG_JOINTS,
    LEFT_LEG_JOINTS,
    RIGHT_SHOULDER,
    RIGHT_ELBOW,
    RIGHT_WRIST,
    LEFT_SHOULDER,
    LEFT_ELBOW,
    LEFT_WRIST,
    LEG_HIP_PITCH_LIMIT,
    LEG_HIP_ROLL_LIMIT,
    LEG_KNEE_LIMIT,
    LEG_VALID_FRAMES,
    LEG_RETURN_DELAY_SEC,
    DEFAULT_IK_LEG_CALIBRATION,
    load_ik_leg_calibration,
    save_ik_leg_calibration,
    compute_ik_leg_calibration_offsets,
    get_ik_leg_proportions,
    map_legs_to_joints_ik,
)
from g1_ik_solver import (  # noqa: E402
    LegProportions,
    LegIKSolver,
    forward_kinematics_leg,
    forward_kinematics_leg_full,
    solve_leg_ik_numerical,
    estimate_leg_proportions_from_landmarks,
    robot_to_mediapipe_point,
    R_HIP_PITCH_POS,
    R_KNEE_POS,
    R_ANKLE_ROLL_POS,
    L_HIP_PITCH_POS,
    L_KNEE_POS,
    L_ANKLE_ROLL_POS,
)
from pose_to_mujoco import BilateralIKLegTracker, SessionRecorder  # noqa: E402
from replay_session import load_recording, replay  # noqa: E402


class FakeLandmark:
    """Minimal MediaPipe-like 3D landmark for deterministic headless testing."""

    def __init__(self, x, y, z, visibility=0.95):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility


def make_pose_landmarks_from_robot_leg_points(
    r_hip=None, r_knee=None, r_ankle=None,
    l_hip=None, l_knee=None, l_ankle=None,
    vis=0.95,
):
    """Build 33-landmark pose list from G1 robot-frame leg coordinates."""
    lms = [FakeLandmark(0.0, 0.0, 0.0, visibility=vis) for _ in range(33)]

    def _to_fake(pt_robot):
        mp_pt = robot_to_mediapipe_point(np.asarray(pt_robot, dtype=float))
        return FakeLandmark(float(mp_pt[0]), float(mp_pt[1]), float(mp_pt[2]), visibility=vis)

    r_hip_pt = R_HIP_PITCH_POS if r_hip is None else r_hip
    r_knee_pt = R_KNEE_POS if r_knee is None else r_knee
    r_ankle_pt = R_ANKLE_ROLL_POS if r_ankle is None else r_ankle
    l_hip_pt = L_HIP_PITCH_POS if l_hip is None else l_hip
    l_knee_pt = L_KNEE_POS if l_knee is None else l_knee
    l_ankle_pt = L_ANKLE_ROLL_POS if l_ankle is None else l_ankle

    lms[RIGHT_HIP] = _to_fake(r_hip_pt)
    lms[RIGHT_KNEE] = _to_fake(r_knee_pt)
    lms[RIGHT_ANKLE] = _to_fake(r_ankle_pt)
    lms[LEFT_HIP] = _to_fake(l_hip_pt)
    lms[LEFT_KNEE] = _to_fake(l_knee_pt)
    lms[LEFT_ANKLE] = _to_fake(l_ankle_pt)

    # Populate arms cleanly for SessionRecorder tests
    lms[RIGHT_SHOULDER] = FakeLandmark(0.18, -0.35, 0.0, visibility=vis)
    lms[RIGHT_ELBOW] = FakeLandmark(0.20, -0.05, 0.0, visibility=vis)
    lms[RIGHT_WRIST] = FakeLandmark(0.20, 0.25, 0.0, visibility=vis)
    lms[LEFT_SHOULDER] = FakeLandmark(-0.18, -0.35, 0.0, visibility=vis)
    lms[LEFT_ELBOW] = FakeLandmark(-0.20, -0.05, 0.0, visibility=vis)
    lms[LEFT_WRIST] = FakeLandmark(-0.20, 0.25, 0.0, visibility=vis)
    return lms


def test_1_ik_imports_and_missing_dependency_error():
    print("\n=== IK TEST 1: Helper Imports & Missing Dependency Error ===")
    assert g1_common._check_ik_available() is True
    for fn_name in (
        "LegProportions",
        "LegIKSolver",
        "solve_leg_ik_numerical",
        "forward_kinematics_leg",
        "forward_kinematics_leg_full",
        "estimate_leg_proportions_from_landmarks",
        "compute_ik_leg_targets",
        "get_ik_joint_names",
        "get_direct_joint_names",
        "mediapipe_to_robot_point",
        "apply_waist_yaw_compensation",
    ):
        obj = getattr(g1_common, fn_name, None)
        assert obj is not None, f"{fn_name} should be bound in g1_common globals"
        assert "Stub" not in str(obj) and "_raise_ik_unavailable" not in repr(obj), (
            f"{fn_name} remained an uninitialized stub!"
        )

    # Trigger calibration directly through g1_common (this previously crashed with stub error)
    neutral_lms = make_pose_landmarks_from_robot_leg_points()
    cal = compute_ik_leg_calibration_offsets(neutral_lms)
    assert "right" in cal and "left" in cal
    assert cal["right"]["hip_to_knee"] > 0.2 and cal["left"]["knee_to_ankle"] > 0.2

    # Simulate missing dependency import error and verify explicit RuntimeError message
    real_import = builtins.__import__

    def _failing_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "g1_ik_solver":
            raise ImportError("Simulated missing g1_ik_solver dependency")
        return real_import(name, globals, locals, fromlist, level)

    orig_avail = g1_common._IK_AVAILABLE
    orig_err = g1_common._IK_IMPORT_ERROR
    try:
        g1_common._IK_AVAILABLE = None
        g1_common._IK_IMPORT_ERROR = None
        with mock.patch.object(builtins, "__import__", side_effect=_failing_import):
            ok = g1_common._check_ik_available()
            assert ok is False
            assert "Simulated missing g1_ik_solver dependency" in g1_common._IK_IMPORT_ERROR
            try:
                g1_common.compute_ik_leg_calibration_offsets(neutral_lms)
                raise AssertionError("Expected RuntimeError when IK unavailable")
            except RuntimeError as exc:
                assert "Simulated missing g1_ik_solver dependency" in str(exc)
            try:
                g1_common.estimate_leg_proportions_from_landmarks(
                    np.zeros(3), np.array([0, 0.3, 0]), np.array([0, 0.6, 0])
                )
                raise AssertionError("Expected RuntimeError from stub fallback")
            except RuntimeError as exc:
                assert "Simulated missing g1_ik_solver dependency" in str(exc)
    finally:
        g1_common._IK_AVAILABLE = None
        g1_common._IK_IMPORT_ERROR = None
        assert g1_common._check_ik_available() is True
    assert g1_common._IK_AVAILABLE is True and orig_avail is True and orig_err is None
    print("  PASS: All 11 IK symbols bound globally and missing dependencies fail loudly")


def test_2_neutral_standing_and_fk_roundtrip():
    print("\n=== IK TEST 2: Neutral Standing Pose ===")
    for side, foot in (("right", R_ANKLE_ROLL_POS), ("left", L_ANKLE_ROLL_POS)):
        sol = solve_leg_ik_numerical(target_foot_pos=foot, side=side)
        for j, val in sol.items():
            assert abs(val) < 1e-4, f"{side} neutral {j}={val} should be ~0"
        fk = forward_kinematics_leg(sol, side)
        err = float(np.linalg.norm(fk - foot))
        assert err < 1e-4, f"{side} neutral FK error {err:.6f}m"
    print("  PASS: Both legs solve exact neutral 0.0 rad (<0.1mm FK error)")


def test_3_to_6_kinematic_motions(controller):
    print("\n=== IK TESTS 3-6: Knee Bend, Leg Lift, Forward/Back, Squat ===")
    # Helper to construct expected reachable foot/knee targets from exact FK of real G1 angles
    # Test 3: Left & Right knee bending (hip_pitch ~ -0.35, knee ~ +0.85)
    r_bend_angles = {
        "right_hip_pitch_joint": -0.35, "right_hip_roll_joint": 0.0, "right_hip_yaw_joint": 0.0,
        "right_knee_joint": 0.85, "right_ankle_pitch_joint": 0.0, "right_ankle_roll_joint": 0.0,
    }
    l_bend_angles = {
        "left_hip_pitch_joint": -0.40, "left_hip_roll_joint": 0.0, "left_hip_yaw_joint": 0.0,
        "left_knee_joint": 0.95, "left_ankle_pitch_joint": 0.0, "left_ankle_roll_joint": 0.0,
    }
    r_fk = forward_kinematics_leg_full(r_bend_angles, "right")
    l_fk = forward_kinematics_leg_full(l_bend_angles, "left")
    r_sol = solve_leg_ik_numerical(r_fk["right_ankle_roll_joint"], r_fk["right_knee_joint"], side="right")
    l_sol = solve_leg_ik_numerical(l_fk["left_ankle_roll_joint"], l_fk["left_knee_joint"], side="left")
    assert abs(r_sol["right_knee_joint"] - 0.85) < 0.05 and r_sol["right_knee_joint"] > 0.7
    assert abs(l_sol["left_knee_joint"] - 0.95) < 0.05 and l_sol["left_knee_joint"] > 0.8

    # Test 4: Leg lifting sideways (right abduct < -0.25, left abduct > +0.25)
    r_abd = solve_leg_ik_numerical(
        forward_kinematics_leg({"right_hip_roll_joint": -0.38}, "right"), side="right"
    )
    l_abd = solve_leg_ik_numerical(
        forward_kinematics_leg({"left_hip_roll_joint": +0.38}, "left"), side="left"
    )
    assert r_abd["right_hip_roll_joint"] < -0.30, f"Right abduct should be negative: {r_abd}"
    assert l_abd["left_hip_roll_joint"] > 0.30, f"Left abduct should be positive: {l_abd}"

    # Test 5: Forward vs Backward leg swing
    r_fwd = solve_leg_ik_numerical(
        forward_kinematics_leg({"right_hip_pitch_joint": -0.55, "right_knee_joint": 0.25}, "right"), side="right"
    )
    r_back = solve_leg_ik_numerical(
        forward_kinematics_leg({"right_hip_pitch_joint": +0.45, "right_knee_joint": 0.15}, "right"), side="right"
    )
    assert r_fwd["right_hip_pitch_joint"] < -0.45, f"Forward leg raise must have negative hip_pitch: {r_fwd}"
    assert r_back["right_hip_pitch_joint"] > 0.35, f"Backward leg swing must have positive hip_pitch: {r_back}"

    # Test 6: Squatting (pelvis lowers, feet lift +0.18m symmetrically in pelvis frame)
    for side, neutral_foot in (("right", R_ANKLE_ROLL_POS), ("left", L_ANKLE_ROLL_POS)):
        squat_target = neutral_foot + np.array([0.0, 0.0, 0.18])
        sq_sol = solve_leg_ik_numerical(squat_target, side=side)
        sq_fk = forward_kinematics_leg(sq_sol, side)
        assert float(np.linalg.norm(sq_fk - squat_target)) < 0.005, f"Squat FK error too large for {side}"
        assert sq_sol[f"{side}_hip_pitch_joint"] < -0.5
        assert sq_sol[f"{side}_knee_joint"] > 1.3

    print("  PASS: Knee bend, abduction, forward/back swing, and squat (<5mm FK) verified")


def test_7_to_10_asymmetric_limits_invalid_and_stability(controller):
    print("\n=== IK TESTS 7-10: Asymmetric Legs, Limits, Invalid/NaN, Unreachable Stability ===")
    # Test 7: Asymmetric right forward lift + left backward swing via map_legs_to_joints_ik
    r_fk = forward_kinematics_leg_full(
        {"right_hip_pitch_joint": -0.60, "right_knee_joint": 0.80}, "right"
    )
    l_fk = forward_kinematics_leg_full(
        {"left_hip_pitch_joint": +0.35, "left_hip_roll_joint": +0.25, "left_knee_joint": 0.20}, "left"
    )
    asym_lms = make_pose_landmarks_from_robot_leg_points(
        r_hip=r_fk["right_hip_pitch_joint"], r_knee=r_fk["right_knee_joint"], r_ankle=r_fk["right_ankle_roll_joint"],
        l_hip=l_fk["left_hip_pitch_joint"], l_knee=l_fk["left_knee_joint"], l_ankle=l_fk["left_ankle_roll_joint"],
    )
    targets, solvers = map_legs_to_joints_ik(asym_lms, controller.joint_ranges, apply_smoothing=False)
    assert targets["right_hip_pitch_joint"] < -0.45 and targets["right_knee_joint"] > 0.65
    assert targets["left_hip_pitch_joint"] > 0.25 and targets["left_hip_roll_joint"] > 0.15

    # Test 8 & 10: Joint-limit enforcement & unreachable targets (far reach + collapsed inside hip)
    for side in ("right", "left"):
        for extreme in (
            np.array([2.5, -2.5, 2.0]),
            np.array([-2.0, 2.0, -3.0]),
            np.array([0.0, 0.0, -0.05]),
        ):
            sol = solve_leg_ik_numerical(extreme, side=side)
            assert all(np.isfinite(v) for v in sol.values()), f"Non-finite IK result on {extreme}"
            assert -LEG_HIP_PITCH_LIMIT <= sol[f"{side}_hip_pitch_joint"] <= LEG_HIP_PITCH_LIMIT
            assert -LEG_HIP_ROLL_LIMIT <= sol[f"{side}_hip_roll_joint"] <= LEG_HIP_ROLL_LIMIT
            assert 0.0 <= sol[f"{side}_knee_joint"] <= LEG_KNEE_LIMIT
            for j, val in sol.items():
                low, high = controller.joint_ranges[j]
                assert low <= val <= high, f"Joint {j}={val} outside MJCF range [{low}, {high}]"

    # Test 9: Invalid / missing / NaN / zero-length landmarks handled safely without crashing
    solver = LegIKSolver("right")
    held = solver.compute_targets(np.array([0.06, 0.10, 0.0]), np.array([0.12, 0.43, 0.05]), np.array([0.12, 0.75, 0.05]))
    for bad in (
        (None, np.zeros(3), np.zeros(3)),
        (np.array([np.nan, 0.0, 0.0]), np.array([0.0, 0.4, 0.0]), np.array([0.0, 0.8, 0.0])),
        (np.array([0.0, 0.0, np.inf]), np.array([0.0, 0.4, 0.0]), np.array([0.0, 0.8, 0.0])),
        (np.zeros(3), np.zeros(3), np.zeros(3)),  # zero-length segment
    ):
        res = solver.compute_targets(*bad)
        assert res == held, "Invalid landmarks must safely hold prior smoothed pose"

    print("  PASS: Asymmetric legs, limits, NaN/missing guards, and unreachable targets verified")


def test_11_and_12_calibration_and_proportion_scaling(controller):
    print("\n=== IK TESTS 11-12: Calibration Save/Load & Proportion Scaling Effect ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        cal_path = os.path.join(tmpdir, "ik_leg_calibration.json")

        # Tall human leg proportions (hip->knee=0.50m, knee->ankle=0.48m vs G1 ~0.341/0.318)
        tall_lms = [FakeLandmark(0.0, 0.0, 0.0, visibility=0.95) for _ in range(33)]
        tall_lms[RIGHT_HIP] = FakeLandmark(0.10, 0.00, 0.00)
        tall_lms[RIGHT_KNEE] = FakeLandmark(0.10, 0.50, 0.00)
        tall_lms[RIGHT_ANKLE] = FakeLandmark(0.10, 0.98, 0.00)
        tall_lms[LEFT_HIP] = FakeLandmark(-0.10, 0.00, 0.00)
        tall_lms[LEFT_KNEE] = FakeLandmark(-0.10, 0.50, 0.00)
        tall_lms[LEFT_ANKLE] = FakeLandmark(-0.10, 0.98, 0.00)

        cal_data = compute_ik_leg_calibration_offsets(tall_lms)
        assert abs(cal_data["right"]["hip_to_knee"] - 0.50) < 1e-6
        assert abs(cal_data["right"]["knee_to_ankle"] - 0.48) < 1e-6
        assert abs(cal_data["left"]["hip_to_knee"] - 0.50) < 1e-6
        assert abs(cal_data["left"]["knee_to_ankle"] - 0.48) < 1e-6
        assert save_ik_leg_calibration(cal_data, calibration_file=cal_path) is True

        # Ensure global defaults were not mutated by save/load
        assert abs(DEFAULT_IK_LEG_CALIBRATION["right"]["hip_to_knee"] - 0.50) > 0.1

        loaded = load_ik_leg_calibration(calibration_file=cal_path)
        assert abs(loaded["right"]["hip_to_knee"] - 0.50) < 1e-6
        assert abs(loaded["left"]["knee_to_ankle"] - 0.48) < 1e-6

        # Corrupt / zero-length calibration JSON falls back safely to defaults
        bad_path = os.path.join(tmpdir, "bad_ik.json")
        with open(bad_path, "w", encoding="utf-8") as f:
            json.dump({"right": {"hip_to_knee": 0.0, "knee_to_ankle": -0.3}}, f)
        fallback = load_ik_leg_calibration(calibration_file=bad_path)
        assert abs(fallback["right"]["hip_to_knee"] - DEFAULT_IK_LEG_CALIBRATION["right"]["hip_to_knee"]) < 1e-6

        # Verify changing calibrated proportions genuinely alters IK output on a flexed pose!
        # Flexed human pose: hip=[0,-0.1,0], knee=[0.22,-0.1,-0.32], ankle=[0.05,-0.1,-0.65] (in robot coords)
        bent_lms = make_pose_landmarks_from_robot_leg_points(
            r_hip=np.array([0.0, -0.10, 0.0]),
            r_knee=np.array([0.22, -0.10, -0.32]),
            r_ankle=np.array([0.05, -0.10, -0.65]),
            l_hip=np.array([0.0, 0.10, 0.0]),
            l_knee=np.array([0.22, 0.10, -0.32]),
            l_ankle=np.array([0.05, 0.10, -0.65]),
        )
        tall_cal = loaded
        short_cal = {
            "right": {"hip_to_knee": 0.28, "knee_to_ankle": 0.26, "hip_offset_y": 0.10, "hip_offset_z": 0.0},
            "left": {"hip_to_knee": 0.28, "knee_to_ankle": 0.26, "hip_offset_y": 0.10, "hip_offset_z": 0.0},
        }
        t_tall, _ = map_legs_to_joints_ik(bent_lms, controller.joint_ranges, calibration_data=tall_cal, apply_smoothing=False)
        t_short, _ = map_legs_to_joints_ik(bent_lms, controller.joint_ranges, calibration_data=short_cal, apply_smoothing=False)

        diff_knee = abs(t_tall["right_knee_joint"] - t_short["right_knee_joint"])
        diff_hp = abs(t_tall["right_hip_pitch_joint"] - t_short["right_hip_pitch_joint"])
        assert diff_knee > 0.15 or diff_hp > 0.10, (
            f"Calibrated proportions must alter IK output cleanly! tall={t_tall}, short={t_short}"
        )

        # Verify live recalibration via BilateralIKLegTracker updates solvers with no sudden jump
        bt = BilateralIKLegTracker(controller.joint_ranges)
        now = 1.0
        for _ in range(15):
            bt.process_frame(bent_lms, True, True, now, calibration_data=short_cal)
            now += 0.033
        pre_cal_r = dict(bt.right.get_targets())
        bt.update_calibration(tall_cal)
        bt.process_frame(bent_lms, True, True, now, calibration_data=tall_cal)
        post_cal_r = dict(bt.right.get_targets())
        max_jump = max(abs(post_cal_r[j] - pre_cal_r[j]) for j in RIGHT_LEG_JOINTS)
        assert max_jump <= bt.right.max_speed * 0.033 + 1e-6, f"Recalibration caused jump: {max_jump:.3f} rad"
        assert abs(bt._ik_solvers[0].proportions.hip_to_knee - 0.50) < 1e-6

    print(
        f"  PASS: Proportion cal changes IK cleanly (dknee={diff_knee:.2f} rad, dhp={diff_hp:.2f} rad) "
        f"and live update jump={max_jump:.4f} rad"
    )


def test_13_and_14_independent_tracking_loss_and_recovery(controller):
    print("\n=== IK TESTS 13-14: Independent L/R, Tracking Loss, Standing Return & Recovery ===")
    r_lifted = forward_kinematics_leg_full({"right_hip_pitch_joint": -0.6, "right_knee_joint": 0.9}, "right")
    l_lifted = forward_kinematics_leg_full({"left_hip_pitch_joint": -0.5, "left_knee_joint": 0.8}, "left")
    lms_both = make_pose_landmarks_from_robot_leg_points(
        r_hip=r_lifted["right_hip_pitch_joint"], r_knee=r_lifted["right_knee_joint"], r_ankle=r_lifted["right_ankle_roll_joint"],
        l_hip=l_lifted["left_hip_pitch_joint"], l_knee=l_lifted["left_knee_joint"], l_ankle=l_lifted["left_ankle_roll_joint"],
    )

    bt = BilateralIKLegTracker(controller.joint_ranges)
    t = 1.0
    for _ in range(30):
        bt.process_frame(lms_both, True, True, t)
        t += 0.033
    assert bt.right.tracking_active and bt.left.tracking_active
    l_before = bt.left.get_targets()["left_hip_pitch_joint"]
    assert bt.right.get_targets()["right_hip_pitch_joint"] < -0.4
    assert l_before < -0.35

    # Hide left leg AND corrupt left ankle landmark to NaN while moving right leg back to neutral
    lms_r_only = make_pose_landmarks_from_robot_leg_points(
        r_hip=R_HIP_PITCH_POS, r_knee=R_KNEE_POS, r_ankle=R_ANKLE_ROLL_POS,
    )
    lms_r_only[LEFT_ANKLE] = FakeLandmark(np.nan, np.nan, np.nan, visibility=0.05)

    for _ in range(25):  # ~0.825s > 0.5s timeout
        bt.process_frame(lms_r_only, True, False, t)
        t += 0.033

    assert bt.right.tracking_active is True
    assert bt.left.tracking_active is False
    assert abs(bt.left.get_targets()["left_hip_pitch_joint"] - l_before) < 1e-6, "Hidden left leg must hold"
    assert abs(bt.right.get_targets()["right_hip_pitch_joint"]) < 0.15, "Visible right leg must keep moving"

    # Continue hiding left leg past LEG_RETURN_DELAY_SEC -> eases cleanly to standing
    t_lost = t
    while t - t_lost < LEG_RETURN_DELAY_SEC + 3.0:
        bt.process_frame(lms_r_only, True, False, t)
        t += 0.033
    assert abs(bt.left.get_targets()["left_hip_pitch_joint"]) < 1e-6
    assert abs(bt.left.get_targets()["left_knee_joint"]) < 1e-6

    # Re-show left leg -> smoothly resumes without huge single-frame jump
    prev_l = bt.left.get_targets()["left_knee_joint"]
    for _ in range(LEG_VALID_FRAMES + 5):
        bt.process_frame(lms_both, True, True, t)
        cur_l = bt.left.get_targets()["left_knee_joint"]
        assert abs(cur_l - prev_l) <= bt.left.max_speed * 0.033 + 1e-6
        prev_l = cur_l
        t += 0.033
    assert bt.left.tracking_active is True and cur_l > 0.02

    print("  PASS: Independent R/L IK (NaN-safe), hold, return to standing, and smooth resume verified")


def test_15_controller_integration_all_6_joints_per_leg(controller):
    print("\n=== IK TEST 15: Controller Integration (All 6 Joints Per Leg in MuJoCo) ===")
    r_arm = {n: (1.25 if "elbow" in n else 0.0) for n in RIGHT_ARM_JOINTS}
    l_arm = {n: (1.25 if "elbow" in n else 0.0) for n in LEFT_ARM_JOINTS}

    # Test non-zero targets across all 6 DOFs of both legs
    r_target = {
        "right_hip_pitch_joint": -0.45,
        "right_hip_roll_joint": -0.25,
        "right_hip_yaw_joint": 0.20,
        "right_knee_joint": 0.80,
        "right_ankle_pitch_joint": -0.20,
        "right_ankle_roll_joint": 0.12,
    }
    l_target = {
        "left_hip_pitch_joint": -0.35,
        "left_hip_roll_joint": 0.30,
        "left_hip_yaw_joint": -0.22,
        "left_knee_joint": 0.70,
        "left_ankle_pitch_joint": -0.18,
        "left_ankle_roll_joint": -0.12,
    }
    controller.reset_to_standing_pose(r_arm, l_arm)
    for _ in range(700):
        controller.step(r_arm, l_arm, right_leg_targets=r_target, left_leg_targets=l_target)

    for j, tgt in {**r_target, **l_target}.items():
        actual = float(controller.data.qpos[controller.qpos_indices[j]])
        assert abs(actual - tgt) < 0.08, f"Controller failed to drive {j}: tgt={tgt:.3f}, qpos={actual:.3f}"

    print("  PASS: All 12 leg joints (6 right + 6 left) driven to target cleanly by PD controller")


def test_16_ik_csv_recording_and_replay(controller):
    print("\n=== IK TEST 16: IK CSV Recording (6-DOF) & Replay Compatibility ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        rec = SessionRecorder(recordings_dir=tmpdir)
        csv_path = rec.start()

        r_arm = {n: (1.25 if "elbow" in n else 0.0) for n in RIGHT_ARM_JOINTS}
        l_arm = {n: (1.25 if "elbow" in n else 0.0) for n in LEFT_ARM_JOINTS}

        r_fk = forward_kinematics_leg_full({"right_hip_pitch_joint": -0.5, "right_knee_joint": 0.9}, "right")
        l_fk = forward_kinematics_leg_full({"left_hip_roll_joint": 0.3, "left_knee_joint": 0.5}, "left")
        lms = make_pose_landmarks_from_robot_leg_points(
            r_hip=r_fk["right_hip_pitch_joint"], r_knee=r_fk["right_knee_joint"], r_ankle=r_fk["right_ankle_roll_joint"],
            l_hip=l_fk["left_hip_pitch_joint"], l_knee=l_fk["left_knee_joint"], l_ankle=l_fk["left_ankle_roll_joint"],
        )

        bt = BilateralIKLegTracker(controller.joint_ranges)
        t = 1.0
        for _ in range(15):
            bt.process_frame(lms, True, True, t)
            t += 0.033

        r_tgt = bt.right.get_targets()
        l_tgt = bt.left.get_targets()
        # Inject specific non-zero yaw/ankle targets on a sample frame to ensure all 6 DOFs round-trip
        r_tgt["right_hip_yaw_joint"] = 0.18
        r_tgt["right_ankle_pitch_joint"] = -0.15
        r_tgt["right_ankle_roll_joint"] = 0.09
        l_tgt["left_hip_yaw_joint"] = -0.16
        l_tgt["left_ankle_pitch_joint"] = -0.12
        l_tgt["left_ankle_roll_joint"] = -0.08

        rec.log_frame(
            lms,
            {"right_shoulder_pitch_joint": 0.0, "right_shoulder_roll_joint": 0.0, "right_elbow_joint": 1.25},
            {"left_shoulder_pitch_joint": 0.0, "left_shoulder_roll_joint": 0.0, "left_elbow_joint": 1.25},
            r_arm, l_arm, True, True,
            raw_right_leg=bt.right.last_raw,
            raw_left_leg=bt.left.last_raw,
            targets_right_leg=r_tgt,
            targets_left_leg=l_tgt,
            tracking_right_leg_valid=True,
            tracking_left_leg_valid=True,
        )
        # Second frame with tracking lost -> NaN landmarks must hold previous 6-DOF leg targets on replay
        rec.log_frame(
            None,
            None, None, r_arm, l_arm, False, False,
            raw_right_leg=None, raw_left_leg=None,
            targets_right_leg=None, targets_left_leg=None,
            tracking_right_leg_valid=False, tracking_left_leg_valid=False,
        )
        rec.stop()

        frames = load_recording(csv_path)
        assert len(frames) == 2
        assert abs(frames[0]["right_leg_targets"]["right_hip_yaw_joint"] - 0.18) < 1e-5
        assert abs(frames[0]["right_leg_targets"]["right_ankle_pitch_joint"] - (-0.15)) < 1e-5
        assert abs(frames[1]["left_leg_targets"]["left_ankle_roll_joint"] - (-0.08)) < 1e-5

        final = replay(csv_path, speed=1.0, headless=True, settle_sec=1.2)
        assert abs(final["right_leg"]["right_hip_yaw_joint"] - 0.18) < 0.05
        assert abs(final["right_leg"]["right_ankle_pitch_joint"] - (-0.15)) < 0.05
        assert abs(final["left_leg"]["left_ankle_roll_joint"] - (-0.08)) < 0.04

        # Verify raw CSV values were populated (not nan) on frame 0
        with open(csv_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert np.isfinite(float(rows[0]["r_raw_hip_pitch_rad"]))
        assert np.isfinite(float(rows[0]["l_raw_knee_rad"]))

        # Verify legacy partial 3-DOF Stage 4 CSV (missing hip_yaw/ankle_* columns) still loads safely
        legacy_path = os.path.join(tmpdir, "legacy_direct_3dof.csv")
        cols = [c for c in rows[0].keys() if not ("hip_yaw_rad" in c or "ankle_" in c)]
        with open(legacy_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerow({c: rows[0][c] for c in cols})
        legacy_frames = load_recording(legacy_path)
        assert legacy_frames[0]["right_leg_targets"]["right_knee_joint"] > 0.2
        assert legacy_frames[0]["right_leg_targets"]["right_hip_yaw_joint"] == 0.0

    print("  PASS: 6-DOF IK CSV recording, replay actuation, and 3-DOF legacy compatibility verified")


def main():
    controller = G1RobotController()
    test_1_ik_imports_and_missing_dependency_error()
    test_2_neutral_standing_and_fk_roundtrip()
    test_3_to_6_kinematic_motions(controller)
    test_7_to_10_asymmetric_limits_invalid_and_stability(controller)
    test_11_and_12_calibration_and_proportion_scaling(controller)
    test_13_and_14_independent_tracking_loss_and_recovery(controller)
    test_15_controller_integration_all_6_joints_per_leg(controller)
    test_16_ik_csv_recording_and_replay(controller)
    print("\n=== ALL IK LEG SOLVER, CALIBRATION, CONTROLLER & REPLAY TESTS PASSED ===")


if __name__ == "__main__":
    main()
