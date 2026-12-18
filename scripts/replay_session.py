"""
Replay a recorded CameraBot Part 2 CSV session in MuJoCo (bilateral arm tracking).
Reads joint targets from recordings/*.csv and drives the fixed-base G1 model.
"""
import argparse
import csv
import glob
import os
import sys
import time

import mujoco.viewer
import numpy as np

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from g1_common import (  # noqa: E402
    GRIPPER_OPEN_POS,
    LEFT_ARM_JOINTS,
    LEFT_CONTROL_JOINTS,
    LEFT_GRIPPER_JOINTS,
    LEFT_LEG_JOINTS,
    RECORDINGS_DIR,
    RIGHT_ARM_JOINTS,
    RIGHT_CONTROL_JOINTS,
    RIGHT_GRIPPER_JOINTS,
    RIGHT_LEG_JOINTS,
    ALL_LEG_JOINTS,
    G1RobotController,
    WAIST_YAW_JOINT,
    WAIST_YAW_LIMIT,
)


def list_recordings(recordings_dir=RECORDINGS_DIR):
    """Return sorted list of CSV recording paths (newest last)."""
    if not os.path.isdir(recordings_dir):
        return []
    return sorted(glob.glob(os.path.join(recordings_dir, "*.csv")))


def _safe_float(val, default=None):
    """Convert string to float, returning default for NaN, Inf, or malformed values."""
    try:
        f = float(val)
        if not np.isfinite(f):
            return default
        return f
    except (ValueError, TypeError):
        return default


def load_recording(csv_path):
    """Load recorded frames from CSV file (supports both Part 1 and Part 2 formats)."""
    abs_path = os.path.abspath(csv_path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Recording file not found: {abs_path}")

    frames = []
    with open(abs_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []

        # Detect format: Part 1 (right arm only) or Part 2 (bilateral)
        is_bilateral = any("left_" in col for col in fieldnames)

        # Required columns for right arm (always present)
        required_right = {
            "timestamp",
            "target_right_shoulder_pitch_rad",
            "target_right_shoulder_roll_rad",
            "target_right_shoulder_yaw_rad",
            "target_right_elbow_rad",
            "target_right_wrist_roll_rad",
        }
        required_left = {
            "target_left_shoulder_pitch_rad",
            "target_left_shoulder_roll_rad",
            "target_left_shoulder_yaw_rad",
            "target_left_elbow_rad",
            "target_left_wrist_roll_rad",
        }

        if not required_right.issubset(set(fieldnames)):
            raise ValueError(f"CSV missing required right arm columns: {sorted(required_right)}")
        if is_bilateral and not required_left.issubset(set(fieldnames)):
            raise ValueError(f"CSV missing required left arm columns: {sorted(required_left)}")

        # Check if CSV contains recorded gripper targets
        has_right_gripper = {
            "target_right_dex1_finger_joint_1_rad",
            "target_right_dex1_finger_joint_2_rad",
        }.issubset(set(fieldnames))
        has_left_gripper = {
            "target_left_dex1_finger_joint_1_rad",
            "target_left_dex1_finger_joint_2_rad",
        }.issubset(set(fieldnames))

        # Track last valid targets per arm/gripper/waist for holding during tracking loss
        has_waist = "waist_yaw_target_rad" in fieldnames
        has_right_leg = "target_right_hip_pitch_rad" in fieldnames
        has_left_leg = "target_left_hip_pitch_rad" in fieldnames
        last_valid_right = None
        last_valid_left = None
        last_valid_right_gripper = None
        last_valid_left_gripper = None
        last_valid_waist = 0.0
        last_valid_right_leg = None
        last_valid_left_leg = None

        for row in reader:
            # Parse right arm targets with NaN/Inf safety
            right_targets = {
                "right_shoulder_pitch_joint": _safe_float(row["target_right_shoulder_pitch_rad"]),
                "right_shoulder_roll_joint": _safe_float(row["target_right_shoulder_roll_rad"]),
                "right_shoulder_yaw_joint": _safe_float(row["target_right_shoulder_yaw_rad"]),
                "right_elbow_joint": _safe_float(row["target_right_elbow_rad"]),
                "right_wrist_roll_joint": _safe_float(row["target_right_wrist_roll_rad"]),
            }

            # Parse left arm targets
            if is_bilateral:
                left_targets = {
                    "left_shoulder_pitch_joint": _safe_float(row["target_left_shoulder_pitch_rad"]),
                    "left_shoulder_roll_joint": _safe_float(row["target_left_shoulder_roll_rad"]),
                    "left_shoulder_yaw_joint": _safe_float(row["target_left_shoulder_yaw_rad"]),
                    "left_elbow_joint": _safe_float(row["target_left_elbow_rad"]),
                    "left_wrist_roll_joint": _safe_float(row["target_left_wrist_roll_rad"]),
                }
            else:
                # Part 1 format: left arm stays at neutral
                left_targets = {name: 0.0 for name in LEFT_ARM_JOINTS}

            # Check if targets have any NaN/Inf - if so, use last valid for that arm
            right_has_invalid = any(v is None or not np.isfinite(v) for v in right_targets.values())
            left_has_invalid = any(v is None or not np.isfinite(v) for v in left_targets.values())

            if right_has_invalid and last_valid_right is not None:
                right_targets = dict(last_valid_right)
            elif right_has_invalid and last_valid_right is None:
                # No previous valid - use safe neutral standing for right arm
                right_targets = {name: 0.0 for name in RIGHT_ARM_JOINTS}

            if left_has_invalid and last_valid_left is not None:
                left_targets = dict(last_valid_left)
            elif left_has_invalid and last_valid_left is None:
                # No previous valid - use safe neutral standing for left arm
                left_targets = {name: 0.0 for name in LEFT_ARM_JOINTS}

            # Update last valid if current targets are valid
            if not right_has_invalid:
                last_valid_right = dict(right_targets)
            if not left_has_invalid:
                last_valid_left = dict(left_targets)

            # Parse optional gripper targets (Part 2 hand-tracking format)
            if has_right_gripper:
                r_grip = {
                    "right_dex1_finger_joint_1": _safe_float(row.get("target_right_dex1_finger_joint_1_rad")),
                    "right_dex1_finger_joint_2": _safe_float(row.get("target_right_dex1_finger_joint_2_rad")),
                }
                if any(v is None or not np.isfinite(v) for v in r_grip.values()):
                    r_grip = dict(last_valid_right_gripper) if last_valid_right_gripper is not None else {
                        name: GRIPPER_OPEN_POS for name in RIGHT_GRIPPER_JOINTS
                    }
                else:
                    last_valid_right_gripper = dict(r_grip)
                right_targets.update(r_grip)

            if has_left_gripper:
                l_grip = {
                    "left_dex1_finger_joint_1": _safe_float(row.get("target_left_dex1_finger_joint_1_rad")),
                    "left_dex1_finger_joint_2": _safe_float(row.get("target_left_dex1_finger_joint_2_rad")),
                }
                if any(v is None or not np.isfinite(v) for v in l_grip.values()):
                    l_grip = dict(last_valid_left_gripper) if last_valid_left_gripper is not None else {
                        name: GRIPPER_OPEN_POS for name in LEFT_GRIPPER_JOINTS
                    }
                else:
                    last_valid_left_gripper = dict(l_grip)
                left_targets.update(l_grip)

            # Parse optional waist target (Stage 3 format), holding last valid and clamping safely
            waist_target = 0.0
            if has_waist:
                parsed_waist = _safe_float(row.get("waist_yaw_target_rad"))
                if parsed_waist is None or not np.isfinite(parsed_waist):
                    waist_target = last_valid_waist
                else:
                    waist_target = float(np.clip(parsed_waist, -WAIST_YAW_LIMIT, WAIST_YAW_LIMIT))
                    last_valid_waist = waist_target

            # Parse optional leg targets (Stage 4 direct or IK 6-DOF format), holding last valid
            right_leg_targets = {name: 0.0 for name in RIGHT_LEG_JOINTS}
            left_leg_targets = {name: 0.0 for name in LEFT_LEG_JOINTS}
            if has_right_leg:
                right_leg_col_map = (
                    ("right_hip_pitch_joint", "target_right_hip_pitch_rad"),
                    ("right_hip_roll_joint", "target_right_hip_roll_rad"),
                    ("right_hip_yaw_joint", "target_right_hip_yaw_rad"),
                    ("right_knee_joint", "target_right_knee_rad"),
                    ("right_ankle_pitch_joint", "target_right_ankle_pitch_rad"),
                    ("right_ankle_roll_joint", "target_right_ankle_roll_rad"),
                )
                right_leg_targets = {
                    joint_name: (_safe_float(row.get(col)) if col in fieldnames else 0.0)
                    for joint_name, col in right_leg_col_map
                }
                if any(v is None or not np.isfinite(v) for v in right_leg_targets.values()):
                    right_leg_targets = dict(last_valid_right_leg) if last_valid_right_leg is not None else \
                        {name: 0.0 for name in RIGHT_LEG_JOINTS}
                else:
                    last_valid_right_leg = dict(right_leg_targets)

            if has_left_leg:
                left_leg_col_map = (
                    ("left_hip_pitch_joint", "target_left_hip_pitch_rad"),
                    ("left_hip_roll_joint", "target_left_hip_roll_rad"),
                    ("left_hip_yaw_joint", "target_left_hip_yaw_rad"),
                    ("left_knee_joint", "target_left_knee_rad"),
                    ("left_ankle_pitch_joint", "target_left_ankle_pitch_rad"),
                    ("left_ankle_roll_joint", "target_left_ankle_roll_rad"),
                )
                left_leg_targets = {
                    joint_name: (_safe_float(row.get(col)) if col in fieldnames else 0.0)
                    for joint_name, col in left_leg_col_map
                }
                if any(v is None or not np.isfinite(v) for v in left_leg_targets.values()):
                    left_leg_targets = dict(last_valid_left_leg) if last_valid_left_leg is not None else \
                        {name: 0.0 for name in LEFT_LEG_JOINTS}
                else:
                    last_valid_left_leg = dict(left_leg_targets)

            # Tracking status: bilateral format has separate statuses
            tracking_right = row.get("right_tracking_status", row.get("tracking_status", "unknown"))
            tracking_left = row.get("left_tracking_status", "unknown")
            tracking_waist = row.get("waist_tracking_status", "unknown") if has_waist else "unknown"
            tracking_right_leg = row.get("right_leg_tracking_status", "unknown") if has_right_leg else "unknown"
            tracking_left_leg = row.get("left_leg_tracking_status", "unknown") if has_left_leg else "unknown"

            frames.append({
                "timestamp": float(row["timestamp"]),
                "right_targets": right_targets,
                "left_targets": left_targets,
                "right_leg_targets": right_leg_targets,
                "left_leg_targets": left_leg_targets,
                "waist_target": waist_target,
                "tracking_right": tracking_right,
                "tracking_left": tracking_left,
                "tracking_waist": tracking_waist,
                "tracking_right_leg": tracking_right_leg,
                "tracking_left_leg": tracking_left_leg,
                # Hand calibration data (Part 2 enhanced format)
                "right_hand_open_cal": _safe_float(row.get("right_hand_open_cal")),
                "right_hand_fist_cal": _safe_float(row.get("right_hand_fist_cal")),
                "left_hand_open_cal": _safe_float(row.get("left_hand_open_cal")),
                "left_hand_fist_cal": _safe_float(row.get("left_hand_fist_cal")),
            })

    if not frames:
        raise ValueError(f"Recording file contains no data rows: {abs_path}")
    return frames


def _validate_targets(targets, control_joints, label):
    """Validate targets dict - replace any NaN/Inf with safe default as last resort."""
    validated = {}
    for name in control_joints:
        default_val = GRIPPER_OPEN_POS if "dex1_finger" in name else 0.0
        val = targets.get(name, default_val)
        if val is None or not np.isfinite(val):
            validated[name] = default_val
        else:
            validated[name] = val
    return validated


def _clamp_waist_target(val):
    """Validate and clamp a waist target to conservative limits."""
    if val is None or not np.isfinite(val):
        return 0.0
    return float(np.clip(val, -WAIST_YAW_LIMIT, WAIST_YAW_LIMIT))


def replay(csv_path, speed=1.0, headless=False, settle_sec=0.5):
    """Replay recorded bilateral arm targets in MuJoCo."""
    if speed <= 0:
        raise ValueError("Playback speed must be positive")

    frames = load_recording(csv_path)
    controller = G1RobotController()

    # Initialize with first frame's targets (already validated by load_recording)
    right_init = frames[0]["right_targets"]
    left_init = frames[0]["left_targets"]
    controller.reset_to_standing_pose(right_arm_pose=right_init, left_arm_pose=left_init)

    duration = frames[-1]["timestamp"] - frames[0]["timestamp"]
    print(f"Replaying {len(frames)} frames ({duration:.2f}s) from: {os.path.abspath(csv_path)} at {speed:.2f}x")

    if headless:
        t0 = frames[0]["timestamp"]
        sim_dt = controller.model.opt.timestep
        idx = 0
        total_sim_time = max(duration / speed, sim_dt) + max(0.0, settle_sec)
        n_steps = int(total_sim_time / sim_dt) + 1
        for step in range(n_steps):
            target_ts = t0 + step * sim_dt * speed
            while idx + 1 < len(frames) and frames[idx + 1]["timestamp"] <= target_ts:
                idx += 1
            # Final defensive validation before sending to controller
            right_tgt = _validate_targets(frames[idx]["right_targets"], RIGHT_CONTROL_JOINTS, "right")
            left_tgt = _validate_targets(frames[idx]["left_targets"], LEFT_CONTROL_JOINTS, "left")
            right_leg_tgt = _validate_targets(frames[idx].get("right_leg_targets", {}), RIGHT_LEG_JOINTS, "right_leg")
            left_leg_tgt = _validate_targets(frames[idx].get("left_leg_targets", {}), LEFT_LEG_JOINTS, "left_leg")
            waist_target = _clamp_waist_target(frames[idx].get("waist_target", 0.0))
            controller.step(right_tgt, left_tgt, waist_target=waist_target,
                          right_leg_targets=right_leg_tgt, left_leg_targets=left_leg_tgt)
        final_right = {
            name: float(controller.data.qpos[controller.qpos_indices[name]])
            for name in RIGHT_ARM_JOINTS
        }
        final_left = {
            name: float(controller.data.qpos[controller.qpos_indices[name]])
            for name in LEFT_ARM_JOINTS
        }
        final_right_gripper = {
            name: float(controller.data.qpos[controller.qpos_indices[name]])
            for name in RIGHT_GRIPPER_JOINTS
        }
        final_left_gripper = {
            name: float(controller.data.qpos[controller.qpos_indices[name]])
            for name in LEFT_GRIPPER_JOINTS
        }
        final_waist = {
            WAIST_YAW_JOINT: float(controller.data.qpos[controller.qpos_indices[WAIST_YAW_JOINT]])
        }
        final_right_leg = {
            name: float(controller.data.qpos[controller.qpos_indices[name]])
            for name in RIGHT_LEG_JOINTS
        }
        final_left_leg = {
            name: float(controller.data.qpos[controller.qpos_indices[name]])
            for name in LEFT_LEG_JOINTS
        }
        print("Headless replay complete.")
        print("Final right arm positions:", final_right)
        print("Final left arm positions:", final_left)
        print("Final right leg positions:", final_right_leg)
        print("Final left leg positions:", final_left_leg)
        print("Final waist position:", final_waist)
        return {
            "right": final_right,
            "left": final_left,
            "right_gripper": final_right_gripper,
            "left_gripper": final_left_gripper,
            "right_leg": final_right_leg,
            "left_leg": final_left_leg,
            "waist": final_waist,
        }

    running = True

    def key_callback(key):
        nonlocal running
        if key == 256:  # ESC
            running = False

    with mujoco.viewer.launch_passive(controller.model, controller.data, key_callback=key_callback) as viewer:
        viewer.cam.distance = 2.5
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -15
        viewer.cam.lookat = [0, 0, 1.0]
        viewer.sync()

        t0 = frames[0]["timestamp"]
        wall_start = time.perf_counter()
        idx = 0

        while viewer.is_running() and running:
            elapsed = (time.perf_counter() - wall_start) * speed
            target_ts = t0 + elapsed
            while idx + 1 < len(frames) and frames[idx + 1]["timestamp"] <= target_ts:
                idx += 1

            # Final defensive validation before sending to controller
            right_tgt = _validate_targets(frames[idx]["right_targets"], RIGHT_CONTROL_JOINTS, "right")
            left_tgt = _validate_targets(frames[idx]["left_targets"], LEFT_CONTROL_JOINTS, "left")
            right_leg_tgt = _validate_targets(frames[idx].get("right_leg_targets", {}), RIGHT_LEG_JOINTS, "right_leg")
            left_leg_tgt = _validate_targets(frames[idx].get("left_leg_targets", {}), LEFT_LEG_JOINTS, "left_leg")
            waist_target = _clamp_waist_target(frames[idx].get("waist_target", 0.0))
            controller.step(right_tgt, left_tgt, waist_target=waist_target,
                          right_leg_targets=right_leg_tgt, left_leg_targets=left_leg_tgt)
            viewer.sync()

            if idx >= len(frames) - 1 and elapsed > duration + 1.0:
                print("\nReplay finished. Press ESC or close the viewer window to exit.")
                final_right = _validate_targets(frames[-1]["right_targets"], RIGHT_CONTROL_JOINTS, "right")
                final_left = _validate_targets(frames[-1]["left_targets"], LEFT_CONTROL_JOINTS, "left")
                final_right_leg = _validate_targets(frames[-1].get("right_leg_targets", {}), RIGHT_LEG_JOINTS, "right_leg")
                final_left_leg = _validate_targets(frames[-1].get("left_leg_targets", {}), LEFT_LEG_JOINTS, "left_leg")
                final_waist = _clamp_waist_target(frames[-1].get("waist_target", 0.0))
                while viewer.is_running() and running:
                    controller.step(final_right, final_left, waist_target=final_waist,
                                  right_leg_targets=final_right_leg, left_leg_targets=final_left_leg)
                    viewer.sync()
                    time.sleep(0.01)
                break

            time.sleep(0.001)

    return None


def main():
    parser = argparse.ArgumentParser(description="Replay a recorded CameraBot CSV session in MuJoCo (bilateral)")
    parser.add_argument("csv_path", nargs="?", help="Path to CSV recording (defaults to newest in recordings/)")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (default: 1.0)")
    parser.add_argument("--list", action="store_true", help="List available recordings in recordings/")
    parser.add_argument("--headless", action="store_true", help="Run replay without opening viewer window")
    args = parser.parse_args()

    if args.list:
        files = list_recordings()
        if not files:
            print(f"No recordings found in {RECORDINGS_DIR}")
        else:
            print(f"Recordings in {RECORDINGS_DIR}:")
            for f in files:
                print(f"  {f}")
        return

    csv_path = args.csv_path
    if csv_path is None:
        files = list_recordings()
        if not files:
            print(f"No recordings found in {RECORDINGS_DIR}. Record one first using pose_to_mujoco.py ('R' key).")
            sys.exit(1)
        csv_path = files[-1]

    replay(csv_path, speed=args.speed, headless=args.headless)


if __name__ == "__main__":
    main()