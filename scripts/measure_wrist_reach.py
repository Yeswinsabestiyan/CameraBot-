"""
Script to measure reachable wrist positions for table/cup placement.
Run this and record the wrist positions at various arm configurations.
"""
import os
import sys

import mujoco
import numpy as np

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from g1_common import (
    G1RobotController,
    RIGHT_ARM_JOINTS,
    RIGHT_GRIPPER_JOINTS,
    GRIPPER_OPEN_POS,
    DEFAULT_RIGHT_ARM_HANGING,
    G1_NEUTRAL_RIGHT_ELBOW,
)

def measure_wrist_positions():
    controller = G1RobotController()

    # Get wrist body ID
    wrist_bid = mujoco.mj_name2id(controller.model, mujoco.mjtObj.mjOBJ_BODY, 'right_dex1_base_link')
    if wrist_bid < 0:
        print("ERROR: Could not find right_dex1_base_link body")
        return

    print("Measuring wrist positions at various arm configurations...\n")

    # Configurations to test
    configs = [
        # (pitch, roll, yaw, elbow, wrist_roll, description)
        (0.0, 0.0, 0.0, G1_NEUTRAL_RIGHT_ELBOW, 0.0, "Hanging (neutral)"),
        (-0.5, 0.0, 0.0, G1_NEUTRAL_RIGHT_ELBOW, 0.0, "Pitch -0.5 (forward raise)"),
        (-1.0, 0.0, 0.0, G1_NEUTRAL_RIGHT_ELBOW, 0.0, "Pitch -1.0 (forward raise)"),
        (-1.5, 0.0, 0.0, G1_NEUTRAL_RIGHT_ELBOW, 0.0, "Pitch -1.5 (forward raise)"),
        (-2.0, 0.0, 0.0, G1_NEUTRAL_RIGHT_ELBOW, 0.0, "Pitch -2.0 (forward raise)"),
        (-2.5, 0.0, 0.0, G1_NEUTRAL_RIGHT_ELBOW, 0.0, "Pitch -2.5 (forward raise)"),
        (-0.5, -0.3, 0.0, G1_NEUTRAL_RIGHT_ELBOW, 0.0, "Pitch -0.5, Roll -0.3 (side)"),
        (-1.0, -0.3, 0.0, G1_NEUTRAL_RIGHT_ELBOW, 0.0, "Pitch -1.0, Roll -0.3 (side)"),
        (-1.5, -0.3, 0.0, G1_NEUTRAL_RIGHT_ELBOW, 0.0, "Pitch -1.5, Roll -0.3 (side)"),
        (-0.8, 0.0, 0.0, 1.386, 0.0, "Pitch -0.8, Straight elbow (max reach)"),
        (-1.0, 0.0, 0.0, 1.386, 0.0, "Pitch -1.0, Straight elbow"),
        (-1.2, 0.0, 0.0, 1.386, 0.0, "Pitch -1.2, Straight elbow"),
        (-1.5, 0.0, 0.0, 1.386, 0.0, "Pitch -1.5, Straight elbow"),
        (-0.8, -0.2, 0.0, 1.386, 0.0, "Pitch -0.8, Roll -0.2, Straight elbow"),
        (-1.0, -0.2, 0.0, 1.386, 0.0, "Pitch -1.0, Roll -0.2, Straight elbow"),
        (-1.2, -0.2, 0.0, 1.386, 0.0, "Pitch -1.2, Roll -0.2, Straight elbow"),
    ]

    print(f"{'Description':45s} | {'X':>8s} | {'Y':>8s} | {'Z':>8s} | {'Dist':>7s}")
    print("-" * 85)

    results = []

    for pitch, roll, yaw, elbow, wrist_roll, desc in configs:
        target_positions = dict(DEFAULT_RIGHT_ARM_HANGING)
        target_positions['right_shoulder_pitch_joint'] = pitch
        target_positions['right_shoulder_roll_joint'] = roll
        target_positions['right_shoulder_yaw_joint'] = yaw
        target_positions['right_elbow_joint'] = elbow
        target_positions['right_wrist_roll_joint'] = wrist_roll
        target_positions.update({name: GRIPPER_OPEN_POS for name in RIGHT_GRIPPER_JOINTS})

        # Step simulation to settle
        for _ in range(150):
            controller.step(target_positions)

        mujoco.mj_forward(controller.model, controller.data)
        wrist_pos = controller.data.xpos[wrist_bid].copy()

        # Distance from robot base (pelvis at x=0, y=0)
        dist = np.sqrt(wrist_pos[0]**2 + wrist_pos[1]**2)

        print(f"{desc:45s} | {wrist_pos[0]:+8.3f} | {wrist_pos[1]:+8.3f} | {wrist_pos[2]:+8.3f} | {dist:7.3f}")
        results.append((desc, wrist_pos.copy(), dist))

    print("\n" + "=" * 85)
    print("SUMMARY - Best forward reach positions:")
    print("=" * 85)

    # Sort by forward reach (X positive)
    results.sort(key=lambda x: x[1][0], reverse=True)
    for desc, pos, dist in results[:10]:
        print(f"  {desc:45s} -> X={pos[0]:+.3f} Y={pos[1]:+.3f} Z={pos[2]:+.3f} (dist={dist:.3f})")

    # Also find lowest Z (for table height reference)
    results.sort(key=lambda x: x[1][2])
    print("\nLowest wrist Z positions (table height reference):")
    for desc, pos, dist in results[:5]:
        print(f"  {desc:45s} -> Z={pos[2]:+.3f}")

    return results

if __name__ == "__main__":
    measure_wrist_positions()