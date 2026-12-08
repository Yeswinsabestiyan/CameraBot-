import mujoco
import os

model_path = os.path.join(os.path.dirname(__file__), "..", "assets", "g1_23dof.xml")
model_path = os.path.abspath(model_path)

model = mujoco.MjModel.from_xml_path(model_path)
data = mujoco.MjData(model)

print("=== Initial qpos (after loading, before mj_forward) ===")
for i in range(model.nq):
    if i < model.njnt:
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
    else:
        name = f"dof_{i}"
    print(f"  qpos[{i}] = {data.qpos[i]:.4f}  ({name})")

print("\n=== Right arm joint initial positions ===")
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
    print(f"  {name}: qpos_idx={qpos_idx}, qpos={data.qpos[qpos_idx]:.4f}")

# Now run mj_forward and check again
mujoco.mj_forward(model, data)
print("\n=== After mj_forward ===")
for name in right_arm_joints:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    qpos_idx = model.jnt_qposadr[jid]
    print(f"  {name}: qpos={data.qpos[qpos_idx]:.4f}")