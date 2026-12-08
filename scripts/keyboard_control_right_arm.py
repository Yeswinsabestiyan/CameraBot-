"""
Keyboard control for the Unitree G1 right arm in MuJoCo.
Fixed-base standing configuration with active standing stabilization on all non-tracked joints.
"""
import os
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from g1_common import (  # noqa: E402
    G1RobotController,
    RIGHT_ARM_JOINTS,
    RIGHT_GRIPPER_JOINTS,
    RIGHT_CONTROL_JOINTS,
    RIGHT_ARM_KD,
    RIGHT_ARM_KP,
    RIGHT_GRIPPER_KD,
    RIGHT_GRIPPER_KP,
    GRIPPER_OPEN_POS,
    GRIPPER_CLOSED_POS,
)

STEP_SIZE = 0.05  # radians per key press (~2.9 deg)

# Key mappings (GLFW key codes)
KEY_MAP = {
    87: ("right_shoulder_pitch_joint", +1),  # W - pitch back/down
    83: ("right_shoulder_pitch_joint", -1),  # S - pitch forward/up
    65: ("right_shoulder_roll_joint", +1),   # A - roll inward
    68: ("right_shoulder_roll_joint", -1),   # D - roll outward (side raise)
    81: ("right_shoulder_yaw_joint", +1),    # Q - yaw out
    69: ("right_shoulder_yaw_joint", -1),    # E - yaw in
    90: ("right_elbow_joint", +1),           # Z - extend
    88: ("right_elbow_joint", -1),           # X - bend/flex
    67: ("right_wrist_roll_joint", +1),      # C - roll one way
    86: ("right_wrist_roll_joint", -1),      # V - roll other way
    66: "GRIPPER_OPEN",                      # B - open gripper
    78: "GRIPPER_CLOSE",                     # N - close gripper
    32: "RESET",                             # SPACE
    256: "EXIT",                             # ESC
}


def print_controls(controller):
    print("\n" + "=" * 65)
    print("G1 RIGHT ARM + GRIPPER KEYBOARD CONTROL (FIXED-BASE STANDING)")
    print("=" * 65)
    print("Controls:")
    print("  W/S : Shoulder Pitch  (+backward / -forward raise)")
    print("  A/D : Shoulder Roll   (+inward / -sideways raise)")
    print("  Q/E : Shoulder Yaw    (manual yaw test)")
    print("  Z/X : Elbow           (+extend / -flex)")
    print("  C/V : Wrist Roll      (manual wrist roll test)")
    print("  B   : Gripper Open    (both fingers)")
    print("  N   : Gripper Close   (both fingers)")
    print("  SPACE: Reset right arm + gripper targets to neutral")
    print("  ESC  : Exit")
    print("=" * 65)
    print(f"Step size: {STEP_SIZE:.3f} rad ({np.degrees(STEP_SIZE):.1f} deg)")
    print(f"Gripper: open={GRIPPER_OPEN_POS:.3f}m, closed={GRIPPER_CLOSED_POS:.3f}m")
    for name in RIGHT_CONTROL_JOINTS:
        if name in RIGHT_ARM_JOINTS:
            kp, kd = RIGHT_ARM_KP[name], RIGHT_ARM_KD[name]
        else:
            kp, kd = RIGHT_GRIPPER_KP[name], RIGHT_GRIPPER_KD[name]
        print(
            f"  {name}: range={controller.joint_ranges[name]}, "
            f"Kp={kp}, Kd={kd}, "
            f"force_limit={controller.actuator_force_limits[name]}"
        )
    print()


def main():
    controller = G1RobotController()
    print(f"Loaded model from: {controller.model_path}")

    target_positions = {name: 0.0 for name in RIGHT_ARM_JOINTS}
    target_positions.update({name: GRIPPER_OPEN_POS for name in RIGHT_GRIPPER_JOINTS})
    controller.reset_to_standing_pose(right_arm_pose=target_positions)

    print_controls(controller)

    running = True
    last_print_time = 0.0

    def key_callback(key):
        nonlocal running
        if key == 256:  # ESC
            running = False
            print("\nExiting...")
        elif key == 32:  # SPACE
            for name in RIGHT_ARM_JOINTS:
                target_positions[name] = 0.0
            for name in RIGHT_GRIPPER_JOINTS:
                target_positions[name] = GRIPPER_OPEN_POS
            print("\nReset right arm + gripper targets to neutral.")
        elif key in KEY_MAP:
            action = KEY_MAP[key]
            if isinstance(action, tuple):
                joint_name, direction = action
                target_positions[joint_name] = controller.clamp_to_range(
                    target_positions[joint_name] + direction * STEP_SIZE,
                    joint_name,
                )
            elif action == "GRIPPER_OPEN":
                for name in RIGHT_GRIPPER_JOINTS:
                    target_positions[name] = GRIPPER_OPEN_POS
                print("\nGripper OPEN")
            elif action == "GRIPPER_CLOSE":
                for name in RIGHT_GRIPPER_JOINTS:
                    target_positions[name] = GRIPPER_CLOSED_POS
                print("\nGripper CLOSE")

    with mujoco.viewer.launch_passive(controller.model, controller.data, key_callback=key_callback) as viewer:
        viewer.cam.distance = 2.5
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -15
        viewer.cam.lookat = [0, 0, 1.0]
        viewer.sync()
        last_print_time = time.time()

        while viewer.is_running() and running:
            controller.step(target_positions)
            viewer.sync()

            current_time = time.time()
            if current_time - last_print_time > 0.1:
                print("\r", end="")
                for name in RIGHT_CONTROL_JOINTS:
                    qpos_idx = controller.qpos_indices[name]
                    current = controller.data.qpos[qpos_idx]
                    target = target_positions[name]
                    low, high = controller.joint_ranges[name]
                    error = target - current
                    limit_warn = ""
                    if current < low + 0.05:
                        limit_warn = " [NEAR LOWER]"
                    elif current > high - 0.05:
                        limit_warn = " [NEAR UPPER]"
                    print(
                        f"  {name:28s}: cur={current:+6.3f} tgt={target:+6.3f} err={error:+6.3f}{limit_warn}",
                        end="",
                    )
                print("", end="", flush=True)
                last_print_time = current_time

            time.sleep(0.001)

    print("\nDone!")


if __name__ == "__main__":
    main()
