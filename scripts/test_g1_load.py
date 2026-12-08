import mujoco
import os

# Path to the model
model_path = os.path.join(os.path.dirname(__file__), "..", "assets", "g1_23dof.xml")
model_path = os.path.abspath(model_path)

print(f"Loading model from: {model_path}")

# Load the model
model = mujoco.MjModel.from_xml_path(model_path)
data = mujoco.MjData(model)

print(f"\nModel loaded successfully!")
# model_name attribute doesn't exist in this version
print(f"Number of bodies (nbody): {model.nbody}")
print(f"Number of joints (njnt): {model.njnt}")
print(f"Number of DOFs (nv): {model.nv}")
print(f"Number of actuators (nu): {model.nu}")
print(f"Number of geoms (ngeom): {model.ngeom}")
print(f"Number of sites (nsite): {model.nsite}")

print("\n=== ALL JOINTS ===")
for i in range(model.njnt):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
    jnt_type = model.jnt_type[i]
    jnt_range = model.jnt_range[i]
    jnt_axis = model.jnt_axis[i]
    type_names = {0: "free", 1: "ball", 2: "slide", 3: "hinge"}
    print(f"  [{i:2d}] {name}: type={type_names.get(jnt_type, jnt_type)}, range=[{jnt_range[0]:7.4f}, {jnt_range[1]:7.4f}], axis={jnt_axis}")

print("\n=== ACTUATORS ===")
for i in range(model.nu):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
    joint_id = model.actuator_trnid[i, 0]
    joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) if joint_id >= 0 else "N/A"
    ctrl_range = model.actuator_ctrlrange[i]
    print(f"  [{i:2d}] {name}: joint={joint_name}, ctrl_range={ctrl_range}")

print("\n=== RIGHT ARM JOINTS ===")
right_arm_joints = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint"
]
for joint_name in right_arm_joints:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id >= 0:
        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, joint_name)
        qpos_idx = model.jnt_qposadr[joint_id]
        print(f"  {joint_name}: joint_id={joint_id}, actuator_id={actuator_id}, qpos_idx={qpos_idx}, range={model.jnt_range[joint_id]}")
    else:
        print(f"  {joint_name}: NOT FOUND")

# Quick simulation step to verify
mujoco.mj_step(model, data)
print(f"\nSimulation step successful!")
print(f"qpos (first 10): {data.qpos[:10]}")
