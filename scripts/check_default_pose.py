import mujoco
import os

model_path = os.path.join(os.path.dirname(__file__), "..", "assets", "g1_23dof.xml")
model_path = os.path.abspath(model_path)

model = mujoco.MjModel.from_xml_path(model_path)
data = mujoco.MjData(model)

print("=== Model qpos0 (reference pose) ===")
for i in range(model.nq):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) if i < model.njnt else f"dof_{i}"
    print(f"  qpos0[{i}] = {model.qpos0[i]:.4f}  ({name})")

print("\n=== Right arm joint defaults ===")
right_arm_joints = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint"
]
for name in right_arm_joints:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    qpos_idx = model.jnt_qposadr[jid]
    print(f"  {name}: qpos_idx={qpos_idx}, qpos0={model.qpos0[qpos_idx]:.4f}, range={model.jnt_range[jid]}")

print("\n=== Actuator ctrl_range ===")
for i in range(model.nu):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
    print(f"  {name}: ctrl_range={model.actuator_ctrlrange[i]}")

print("\n=== Joint actuatorfrcrange (from MJCF) ===")
# This is in the MJCF but not directly accessible via Python API easily
# Let's check the joint's actfrclimited and actuatorfrcrange
for i in range(model.njnt):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
    if "right_" in name and ("shoulder" in name or "elbow" in name or "wrist" in name):
        print(f"  {name}: actfrclimited={model.jnt_actfrclimited[i]}, actuatorfrcrange={model.jnt_actuatorfrcrange[i]}")