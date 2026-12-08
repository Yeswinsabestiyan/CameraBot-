import mujoco
import os

model_path = os.path.join(os.path.dirname(__file__), "..", "assets", "g1_23dof.xml")
model_path = os.path.abspath(model_path)

model = mujoco.MjModel.from_xml_path(model_path)

print("=== Actuator force ranges ===")
for i in range(model.nu):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
    frc_range = model.actuator_forcerange[i]
    ctrl_range = model.actuator_ctrlrange[i]
    joint_id = model.actuator_trnid[i, 0]
    joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) if joint_id >= 0 else "N/A"
    print(f"  {name}: joint={joint_name}, forcerange={frc_range}, ctrlrange={ctrl_range}")

print("\n=== Joint actuatorfrcrange (from MJCF) ===")
# Check jnt_actfrcrange
for i in range(model.njnt):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
    if "right_" in name and ("shoulder" in name or "elbow" in name or "wrist" in name):
        print(f"  {name}: actfrclimited={model.jnt_actfrclimited[i]}, actfrcrange={model.jnt_actfrcrange[i]}")