#!/usr/bin/env python
"""
Test script to find valid grasp configurations for a redesigned cup.
Tests different cup dimensions, positions, and arm configurations.
"""
import os
import sys
import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g1_common import (
    G1RobotController,
    DEFAULT_RIGHT_ARM_HANGING,
    GRIPPER_OPEN_POS,
    GRIPPER_CLOSED_POS,
    RIGHT_GRIPPER_JOINTS,
    RIGHT_ARM_JOINTS,
)


def test_cup_grasp(cup_x, cup_y, cup_height, cup_width_y, cup_width_x,
                   pitch, roll, elbow, wrist_roll, finger_open, finger_closed,
                   steps=300):
    """Test a specific cup and arm configuration."""
    controller = G1RobotController()

    # Set cup position
    controller.data.qpos[0:7] = [cup_x, cup_y, 0.821, 1, 0, 0, 0]
    controller.data.qvel[0:6] = 0

    # Target arm configuration
    target = dict(DEFAULT_RIGHT_ARM_HANGING)
    target['right_shoulder_pitch_joint'] = pitch
    target['right_shoulder_roll_joint'] = roll
    target['right_elbow_joint'] = elbow
    target['right_wrist_roll_joint'] = wrist_roll
    target['right_dex1_finger_joint_1'] = finger_open
    target['right_dex1_finger_joint_2'] = finger_open

    # Reset and step to target
    controller.reset_to_standing_pose(right_arm_pose=target)

    # Re-apply cup position (reset_to_standing_pose calls mj_resetData)
    controller.data.qpos[0:7] = [cup_x, cup_y, 0.821, 1, 0, 0, 0]
    controller.data.qvel[0:6] = 0
    mujoco.mj_forward(controller.model, controller.data)

    # Check initial collision
    initial_collision = False
    for i in range(controller.data.ncon):
        con = controller.data.contact[i]
        if con.geom1 == 6 or con.geom2 == 6:  # cup_body
            initial_collision = True
            break

    if initial_collision:
        return None, "initial_collision"

    # Get initial positions
    wrist_bid = mujoco.mj_name2id(controller.model, mujoco.mjtObj.mjOBJ_BODY, 'right_dex1_base_link')
    finger1_bid = mujoco.mj_name2id(controller.model, mujoco.mjtObj.mjOBJ_BODY, 'right_dex1_finger_link_1')
    finger2_bid = mujoco.mj_name2id(controller.model, mujoco.mjtObj.mjOBJ_BODY, 'right_dex1_finger_link_2')
    cup_bid = mujoco.mj_name2id(controller.model, mujoco.mjtObj.mjOBJ_BODY, 'cup')

    init_wrist = controller.data.xpos[wrist_bid].copy()
    init_f1 = controller.data.xpos[finger1_bid].copy()
    init_f2 = controller.data.xpos[finger2_bid].copy()
    init_cup = controller.data.xpos[cup_bid].copy()

    # Close fingers
    target['right_dex1_finger_joint_1'] = finger_closed
    target['right_dex1_finger_joint_2'] = finger_closed

    max_cup_disp = 0.0
    grasp_collision = False
    finger1_cup_contact = False
    finger2_cup_contact = False

    for step in range(steps):
        controller.step(target)

        # Check contacts
        for i in range(controller.data.ncon):
            con = controller.data.contact[i]
            g1, g2 = con.geom1, con.geom2
            if (g1 == 6 and g2 in [73, 76]) or (g2 == 6 and g1 in [73, 76]):  # cup_body vs finger geoms
                if g1 == 73 or g2 == 73:
                    finger1_cup_contact = True
                if g1 == 76 or g2 == 76:
                    finger2_cup_contact = True
            if g1 == 6 or g2 == 6:
                if con.dist < -0.001:
                    grasp_collision = True

        # Track cup displacement
        cup_pos = controller.data.xpos[cup_bid]
        disp = np.linalg.norm(cup_pos[:2] - init_cup[:2])
        max_cup_disp = max(max_cup_disp, disp)

    final_wrist = controller.data.xpos[wrist_bid].copy()
    final_f1 = controller.data.xpos[finger1_bid].copy()
    final_f2 = controller.data.xpos[finger2_bid].copy()
    final_cup = controller.data.xpos[cup_bid].copy()

    # Check if cup lifted (Z increased)
    cup_lifted = final_cup[2] > init_cup[2] + 0.005

    return {
        'init_wrist': init_wrist,
        'init_f1': init_f1,
        'init_f2': init_f2,
        'init_cup': init_cup,
        'final_wrist': final_wrist,
        'final_f1': final_f1,
        'final_f2': final_f2,
        'final_cup': final_cup,
        'cup_lifted': cup_lifted,
        'cup_disp_xy': max_cup_disp,
        'grasp_collision': grasp_collision,
        'f1_contact': finger1_cup_contact,
        'f2_contact': finger2_cup_contact,
        'initial_collision': initial_collision,
    }, "ok"


def main():
    # Cup parameters to test
    cup_heights = [0.05, 0.06, 0.07]  # 50, 60, 70mm
    cup_width_y = 0.024  # 48mm (matches finger gap)
    cup_width_x = 0.035  # 70mm

    # Cup positions to test (based on collision-free workspace)
    cup_positions = [
        (0.22, -0.22),  # wrist at roll=-0.3, pitch=-0.8
        (0.20, -0.20),
        (0.24, -0.20),
        (0.22, -0.24),
        (0.18, -0.22),
        (0.16, -0.20),  # lower wrist Z configs
    ]

    # Arm configurations (from collision-free workspace)
    arm_configs = [
        # pitch, roll, elbow, wrist_roll, description
        (-0.8, -0.3, 1.5, -1.57, "pitch=-0.8, roll=-0.3, elbow=1.5, wr=-1.57"),
        (-0.8, -0.3, 1.5, 1.57, "pitch=-0.8, roll=-0.3, elbow=1.5, wr=1.57"),
        (-0.8, -0.3, 1.5, 0.0, "pitch=-0.8, roll=-0.3, elbow=1.5, wr=0.0"),
        (-0.8, -0.4, 1.5, -1.57, "pitch=-0.8, roll=-0.4, elbow=1.5, wr=-1.57"),
        (-0.8, -0.4, 1.5, 1.57, "pitch=-0.8, roll=-0.4, elbow=1.5, wr=1.57"),
        (-0.8, -0.4, 1.5, 0.0, "pitch=-0.8, roll=-0.4, elbow=1.5, wr=0.0"),
        (-0.9, -0.3, 1.5, -1.57, "pitch=-0.9, roll=-0.3, elbow=1.5, wr=-1.57"),
        (-0.9, -0.3, 1.5, 1.57, "pitch=-0.9, roll=-0.3, elbow=1.5, wr=1.57"),
        (-0.9, -0.3, 1.5, 0.0, "pitch=-0.9, roll=-0.3, elbow=1.5, wr=0.0"),
        (-0.5, -0.4, 1.7, -1.57, "pitch=-0.5, roll=-0.4, elbow=1.7, wr=-1.57 (low Z)"),
        (-0.5, -0.4, 1.7, 1.57, "pitch=-0.5, roll=-0.4, elbow=1.7, wr=1.57 (low Z)"),
        (-0.5, -0.4, 1.7, 0.0, "pitch=-0.5, roll=-0.4, elbow=1.7, wr=0.0 (low Z)"),
    ]

    # Finger positions
    # At wrist_roll=-1.57: finger1 axis = +Z (up when open), finger2 axis = -Z (down when open)
    # Open: finger1 up, finger2 down. Close: finger1 down, finger2 up.
    # GRIPPER_OPEN_POS = 0.0245, GRIPPER_CLOSED_POS = -0.02

    print("=" * 100)
    print(f"{'Cup':>12} {'Pos':>14} {'Arm Config':>50} | {'Lift':>4} {'Disp':>6} {'Coll':>4} {'F1C':>4} {'F2C':>4} | Wrist_Z F1_Z F2_Z CupTop")
    print("=" * 100)

    best_result = None
    best_score = -1

    for cup_h in cup_heights:
        cup_top = 0.821 + cup_h
        for cup_x, cup_y in cup_positions:
            for pitch, roll, elbow, wr, desc in arm_configs:
                result, status = test_cup_grasp(
                    cup_x, cup_y, cup_h, cup_width_y, cup_width_x,
                    pitch, roll, elbow, wr,
                    GRIPPER_OPEN_POS, GRIPPER_CLOSED_POS,
                    steps=200
                )

                if status != "ok":
                    print(f"{cup_h*1000:4.0f}mm ({cup_x:.2f},{cup_y:.2f}) {desc:>50} | {status}")
                    continue

                lifted = "YES" if result['cup_lifted'] else "no"
                disp = f"{result['cup_disp_xy']*1000:5.1f}mm"
                coll = "YES" if result['grasp_collision'] else "no"
                f1c = "YES" if result['f1_contact'] else "no"
                f2c = "YES" if result['f2_contact'] else "no"

                wrist_z = result['final_wrist'][2]
                f1_z = result['final_f1'][2]
                f2_z = result['final_f2'][2]

                print(f"{cup_h*1000:4.0f}mm ({cup_x:.2f},{cup_y:.2f}) {desc:>50} | {lifted:>4} {disp:>6} {coll:>4} {f1c:>4} {f2c:>4} | {wrist_z:.3f} {f1_z:.3f} {f2_z:.3f} {cup_top:.3f}")

                # Score: lifted + contacts - collision - displacement
                score = 0
                if result['cup_lifted']:
                    score += 100
                if result['f1_contact']:
                    score += 10
                if result['f2_contact']:
                    score += 10
                if result['grasp_collision']:
                    score -= 50
                score -= result['cup_disp_xy'] * 1000  # penalty for cup sliding

                if score > best_score:
                    best_score = score
                    best_result = {
                        'cup_h': cup_h, 'cup_x': cup_x, 'cup_y': cup_y,
                        'pitch': pitch, 'roll': roll, 'elbow': elbow, 'wr': wr,
                        'result': result, 'score': score
                    }

    print("\n" + "=" * 100)
    print("BEST CONFIGURATION:")
    print("=" * 100)
    if best_result:
        b = best_result
        r = b['result']
        print(f"Cup: {b['cup_h']*1000:.0f}mm tall at ({b['cup_x']:.2f}, {b['cup_y']:.2f})")
        print(f"Arm: pitch={b['pitch']}, roll={b['roll']}, elbow={b['elbow']}, wrist_roll={b['wr']}")
        print(f"Score: {b['score']:.1f}")
        print(f"Cup lifted: {r['cup_lifted']}")
        print(f"Cup XY displacement: {r['cup_disp_xy']*1000:.1f}mm")
        print(f"Grasp collision: {r['grasp_collision']}")
        print(f"Finger1 contact: {r['f1_contact']}, Finger2 contact: {r['f2_contact']}")
        print(f"Final wrist: ({r['final_wrist'][0]:.3f}, {r['final_wrist'][1]:.3f}, {r['final_wrist'][2]:.3f})")
        print(f"Final finger1: ({r['final_f1'][0]:.3f}, {r['final_f1'][1]:.3f}, {r['final_f1'][2]:.3f})")
        print(f"Final finger2: ({r['final_f2'][0]:.3f}, {r['final_f2'][1]:.3f}, {r['final_f2'][2]:.3f})")
        print(f"Final cup: ({r['final_cup'][0]:.3f}, {r['final_cup'][1]:.3f}, {r['final_cup'][2]:.3f})")
        print(f"Cup top Z: {0.821 + b['cup_h']:.3f}")
    else:
        print("No valid configuration found!")


if __name__ == "__main__":
    main()