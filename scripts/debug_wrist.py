import mujoco
import numpy as np
import os

model_path = os.path.join(os.path.dirname(__file__), "..", "assets", "g1_23dof.xml")
model_path = os.path.abspath(model_path)

model = mujoco.MjModel.from_xml_path(model_path)
data = mujoco.MjData(model)

# Get wrist joint info
jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_wrist_roll_joint")
aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "right_wrist_roll_joint")
qpos_idx = model.jnt_qposadr[jid]
qvel_idx = model.jnt_dofadr[jid]

print(f"Wrist joint: id={jid}, qpos_idx={qpos_idx}, qvel_idx={qvel_idx}")
print(f"Joint range: {model.jnt_range[jid]}")
print(f"Joint axis: {model.jnt_axis[jid]}")
print(f"Actuator forcerange: {model.jnt_actfrcrange[jid]}")

# Check the hand body inertia
hand_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_roll_rubber_hand")
if hand_bid >= 0:
    print(f"\nHand body: id={hand_bid}")
    print(f"  mass: {model.body_mass[hand_bid]}")
    print(f"  ipos: {model.body_ipos[hand_bid]}")
    print(f"  iquat: {model.body_iquat[hand_bid]}")
    print(f"  inertia: {model.body_inertia[hand_bid]}")

# Check parent body (right_shoulder_yaw_link)
parent_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_shoulder_yaw_link")
if parent_bid >= 0:
    print(f"\nParent body (right_shoulder_yaw_link): id={parent_bid}")
    print(f"  mass: {model.body_mass[parent_bid]}")
    print(f"  ipos: {model.body_ipos[parent_bid]}")
    print(f"  iquat: {model.body_iquat[parent_bid]}")
    print(f"  inertia: {model.body_inertia[parent_bid]}")

# Set initial pose
data.qpos[0] = 0.0
data.qpos[1] = 0.0
data.qpos[2] = 0.793
data.qpos[3] = 1.0
data.qpos[4] = 0.0
data.qpos[5] = 0.0
data.qpos[6] = 0.0
data.qpos[qpos_idx] = 0.0
mujoco.mj_forward(model, data)

print(f"\nInitial wrist qpos: {data.qpos[qpos_idx]:.4f}")
print(f"Initial wrist qvel: {data.qvel[qvel_idx]:.4f}")

# Apply some torque and step
data.ctrl[aid] = -10.0  # Negative torque
for i in range(100):
    mujoco.mj_step(model, data)
    if i % 20 == 0:
        print(f"Step {i}: qpos={data.qpos[qpos_idx]:.4f}, qvel={data.qvel[qvel_idx]:.4f}, qacc={data.qacc[qvel_idx]:.4f}")

# Now try positive torque
data.ctrl[aid] = 10.0
for i in range(100):
    mujoco.mj_step(model, data)
    if i % 20 == 0:
        print(f"Step {i+100}: qpos={data.qpos[qpos_idx]:.4f}, qvel={data.qvel[qvel_idx]:.4f}, qacc={data.qacc[qvel_idx]:.4f}")