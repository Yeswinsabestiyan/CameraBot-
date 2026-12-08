import os
import sys

import mujoco
import numpy as np

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from g1_common import G1RobotController, RIGHT_ARM_JOINTS, SAFE_STANDING_POSE  # noqa: E402

controller = G1RobotController()
model = controller.model
data = controller.data

print(f"Loading model from: {controller.model_path}")

# Verify all mesh files referenced exist
print("\n=== MESH VERIFICATION ===")
mesh_names = []
for i in range(model.nmesh):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, i)
    if name:
        mesh_names.append(name)
        print(f"  Mesh {i}: {name}")

print(f"\nTotal meshes in model: {len(mesh_names)}")

# Verify fixed-base pelvis
pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
floating_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
print(f"\n=== FIXED-BASE VERIFICATION ===")
print(f"  floating_base_joint present: {floating_jid >= 0}")
print(f"  nq={model.nq}, nv={model.nv}, njnt={model.njnt}, nu={model.nu}")

# Verify right arm joint-actuator mapping
print("\n=== RIGHT ARM ACTUATOR MAPPING ===")
all_correct = True
for name in RIGHT_ARM_JOINTS:
    aid = controller.actuator_ids[name]
    actuator_joint_id = model.actuator_trnid[aid, 0]
    actuator_joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, actuator_joint_id)

    match = "PASS" if actuator_joint_name == name else "FAIL"
    if actuator_joint_name != name:
        all_correct = False
    print(f"  {name}: actuator={aid}, actuator->joint={actuator_joint_name} [{match}]")

# Verify joint limits
print("\n=== JOINT LIMITS ===")
for name in RIGHT_ARM_JOINTS:
    r = controller.joint_ranges[name]
    print(f"  {name}: [{r[0]:.4f}, {r[1]:.4f}] rad ({np.degrees(r[0]):.1f} deg to {np.degrees(r[1]):.1f} deg)")

# Verify actuator force limits
print("\n=== ACTUATOR FORCE LIMITS ===")
for name in RIGHT_ARM_JOINTS:
    frc = controller.actuator_force_limits[name]
    print(f"  {name}: [{frc[0]:.1f}, {frc[1]:.1f}] Nm")

# Test simulation stability with active standing control
print("\n=== SIMULATION STABILITY TEST (1000 STEPS / 2.0s) ===")
right_arm_targets = {name: 0.0 for name in RIGHT_ARM_JOINTS}
controller.reset_to_standing_pose(right_arm_pose=right_arm_targets)
initial_pelvis_pos = data.xpos[pelvis_bid].copy()

max_leg_waist_drift = 0.0
for _ in range(1000):
    controller.step(right_arm_targets)
    for name, target in SAFE_STANDING_POSE.items():
        q = data.qpos[controller.qpos_indices[name]]
        max_leg_waist_drift = max(max_leg_waist_drift, abs(float(q) - target))

pelvis_shift = float(np.linalg.norm(data.xpos[pelvis_bid] - initial_pelvis_pos))
print(f"Pelvis position: initial={np.round(initial_pelvis_pos, 4)}, final={np.round(data.xpos[pelvis_bid], 4)}, shift={pelvis_shift:.6f} m")
print(f"Max non-tracked joint deviation from standing pose: {max_leg_waist_drift:.4f} rad ({np.degrees(max_leg_waist_drift):.2f} deg)")

print("\n=== VERIFICATION SUMMARY ===")
print(f"Model loads ({len(mesh_names)} meshes): PASS")
print(f"Fixed-base pelvis (no floating_base_joint): {'PASS' if floating_jid < 0 and pelvis_shift < 1e-6 else 'FAIL'}")
print(f"Right arm actuator mapping: {'PASS' if all_correct else 'FAIL'}")
print(f"Standing pose stability: {'PASS' if max_leg_waist_drift < 0.1 else 'FAIL'}")
