import mujoco
import mujoco.viewer
import numpy as np
import os
import time

# Path to the model
model_path = os.path.join(os.path.dirname(__file__), "..", "assets", "g1_23dof.xml")
model_path = os.path.abspath(model_path)

print(f"Loading model from: {model_path}")

# Load the model
model = mujoco.MjModel.from_xml_path(model_path)
data = mujoco.MjData(model)

# Right arm joint names
right_arm_joints = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint"
]

# Get joint and actuator IDs
joint_ids = {}
actuator_ids = {}
joint_ranges = {}
qpos_indices = {}
qvel_indices = {}
actuator_force_limits = {}

print("\n=== RIGHT ARM JOINTS ===")
for name in right_arm_joints:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    joint_ids[name] = jid
    actuator_ids[name] = aid
    joint_ranges[name] = model.jnt_range[jid].copy()
    qpos_indices[name] = model.jnt_qposadr[jid]
    qvel_indices[name] = model.jnt_dofadr[jid]
    actuator_force_limits[name] = model.jnt_actfrcrange[jid].copy()

    # Set high joint stiffness for limit enforcement (MuJoCo uses jnt_stiffness for joint limits)
    model.jnt_stiffness[jid] = 1000.0  # High stiffness for joint limits
    dof_idx = model.jnt_dofadr[jid]
    model.dof_damping[dof_idx] = 10.0  # Damping for joint limits

    print(f"  {name}:")
    print(f"    joint_id={jid}, actuator_id={aid}")
    print(f"    qpos_idx={qpos_indices[name]}, qvel_idx={qvel_indices[name]}")
    print(f"    range={joint_ranges[name]}")
    print(f"    actuator_force_limit={actuator_force_limits[name]}")
    print(f"    stiffness={model.jnt_stiffness[jid]}, damping={model.dof_damping[dof_idx]}")

# Control state - target positions (radians)
target_positions = {name: 0.0 for name in right_arm_joints}
STEP_SIZE = 0.05  # radians per key press (~3 degrees)

# PD controller gains - tuned per joint
KP = {
    "right_shoulder_pitch_joint": 200.0,
    "right_shoulder_roll_joint": 200.0,
    "right_shoulder_yaw_joint": 150.0,
    "right_elbow_joint": 200.0,
    "right_wrist_roll_joint": 150.0,
}
KD = {
    "right_shoulder_pitch_joint": 20.0,
    "right_shoulder_roll_joint": 20.0,
    "right_shoulder_yaw_joint": 15.0,
    "right_elbow_joint": 20.0,
    "right_wrist_roll_joint": 15.0,
}

# Set initial pose - standing upright
data.qpos[0] = 0.0   # x
data.qpos[1] = 0.0   # y
data.qpos[2] = 0.793 # z (pelvis height)
data.qpos[3] = 1.0   # quat_w
data.qpos[4] = 0.0   # quat_x
data.qpos[5] = 0.0   # quat_y
data.qpos[6] = 0.0   # quat_z

# Set all right arm joints to 0 (neutral)
for name in right_arm_joints:
    data.qpos[qpos_indices[name]] = 0.0
    target_positions[name] = 0.0

# Forward kinematics
mujoco.mj_forward(model, data)

# Key mappings (GLFW key codes)
KEY_MAP = {
    87: ("right_shoulder_pitch_joint", +1),  # W - forward
    83: ("right_shoulder_pitch_joint", -1),  # S - backward
    65: ("right_shoulder_roll_joint", +1),   # A - up
    68: ("right_shoulder_roll_joint", -1),   # D - down
    81: ("right_shoulder_yaw_joint", +1),    # Q - twist out
    69: ("right_shoulder_yaw_joint", -1),    # E - twist in
    90: ("right_elbow_joint", +1),           # Z - bend
    88: ("right_elbow_joint", -1),           # X - extend
    67: ("right_wrist_roll_joint", +1),      # C - roll one way
    86: ("right_wrist_roll_joint", -1),      # V - roll other way
    32: "RESET",                              # SPACE
    256: "EXIT",                              # ESC
}

def clamp_to_range(value, joint_name):
    low, high = joint_ranges[joint_name]
    return np.clip(value, low, high)

def clamp_torque(torque, joint_name):
    low, high = actuator_force_limits[joint_name]
    return np.clip(torque, low, high)

def print_controls():
    print("\n" + "="*65)
    print("G1 RIGHT ARM KEYBOARD CONTROL")
    print("="*65)
    print("Controls:")
    print("  W/S : Shoulder Pitch  (forward/back)")
    print("  A/D : Shoulder Roll   (up/down)")
    print("  Q/E : Shoulder Yaw    (twist out/in)")
    print("  Z/X : Elbow           (bend/extend)")
    print("  C/V : Wrist Roll      (roll)")
    print("  SPACE: Reset all to neutral (0)")
    print("  ESC  : Exit")
    print("="*65)
    print(f"Step size: {STEP_SIZE:.3f} rad ({np.degrees(STEP_SIZE):.1f} deg)")
    for name in right_arm_joints:
        print(f"  {name}: Kp={KP[name]}, Kd={KD[name]}, force_limit={actuator_force_limits[name]}")
    print()

# Global state
running = True
last_print_time = 0

def key_callback(key):
    global running, target_positions
    if key == 256:  # ESC
        running = False
        print("\nExiting...")
    elif key == 32:  # SPACE
        for name in right_arm_joints:
            target_positions[name] = 0.0
        print("\nReset all joints to neutral.")
    elif key in KEY_MAP:
        action = KEY_MAP[key]
        if isinstance(action, tuple):
            joint_name, direction = action
            target_positions[joint_name] = clamp_to_range(
                target_positions[joint_name] + direction * STEP_SIZE,
                joint_name
            )

print_controls()

# Launch viewer with key callback
with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
    viewer.cam.distance = 2.5
    viewer.cam.azimuth = 90
    viewer.cam.elevation = -15
    viewer.cam.lookat = [0, 0, 1.0]

    viewer.sync()
    last_print_time = time.time()

    while viewer.is_running() and running:
        # PD control for each right arm joint
        for name in right_arm_joints:
            aid = actuator_ids[name]
            qpos_idx = qpos_indices[name]
            qvel_idx = qvel_indices[name]

            current_pos = data.qpos[qpos_idx]
            current_vel = data.qvel[qvel_idx]
            target_pos = target_positions[name]

            # PD control
            torque = KP[name] * (target_pos - current_pos) - KD[name] * current_vel

            # Clamp to actuator force limits
            torque = clamp_torque(torque, name)
            data.ctrl[aid] = torque

        # Step simulation
        mujoco.mj_step(model, data)
        viewer.sync()

        # Print joint positions periodically
        current_time = time.time()
        if current_time - last_print_time > 0.1:
            print("\r", end="")
            for name in right_arm_joints:
                qpos_idx = qpos_indices[name]
                current = data.qpos[qpos_idx]
                target = target_positions[name]
                low, high = joint_ranges[name]
                error = target - current
                limit_warn = ""
                if current < low + 0.05:
                    limit_warn = " [NEAR LOWER]"
                elif current > high - 0.05:
                    limit_warn = " [NEAR UPPER]"
                print(f"  {name:30s}: cur={current:7.3f} tgt={target:7.3f} err={error:6.3f}{limit_warn}", end="")
            print("", end="", flush=True)
            last_print_time = current_time

        time.sleep(0.001)

print("\nDone!")