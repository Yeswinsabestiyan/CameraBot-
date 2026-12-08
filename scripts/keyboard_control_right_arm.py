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
    RIGHT_ARM_KD,
    RIGHT_ARM_KP,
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
    32: "RESET",                             # SPACE
    256: "EXIT",                             # ESC
}


def print_controls(controller):
    print("\n" + "=" * 65)
    print("G1 RIGHT ARM KEYBOARD CONTROL (FIXED-BASE STANDING)")
    print("=" * 65)
    print("Controls:")
    print("  W/S : Shoulder Pitch  (+backward / -forward raise)")
    print("  A/D : Shoulder Roll   (+inward / -sideways raise)")
    print("  Q/E : Shoulder Yaw    (manual yaw test)")
    print("  Z/X : Elbow           (+extend / -flex)")
    print("  C/V : Wrist Roll      (manual wrist roll test)")
    print("  SPACE: Reset right arm targets to 0.0 rad")
    print("  ESC  : Exit")
    print("=" * 65)
    print(f"Step size: {STEP_SIZE:.3f} rad ({np.degrees(STEP_SIZE):.1f} deg)")
    for name in RIGHT_ARM_JOINTS:
        print(
            f"  {name}: range={controller.joint_ranges[name]}, "
            f"Kp={RIGHT_ARM_KP[name]}, Kd={RIGHT_ARM_KD[name]}, "
            f"force_limit={controller.actuator_force_limits[name]}"
        )
    print()


def main():
    controller = G1RobotController()
    print(f"Loaded model from: {controller.model_path}")

    target_positions = {name: 0.0 for name in RIGHT_ARM_JOINTS}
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
            print("\nReset right arm targets to 0.0 rad.")
        elif key in KEY_MAP:
            action = KEY_MAP[key]
            if isinstance(action, tuple):
                joint_name, direction = action
                target_positions[joint_name] = controller.clamp_to_range(
                    target_positions[joint_name] + direction * STEP_SIZE,
                    joint_name,
                )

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
                for name in RIGHT_ARM_JOINTS:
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
