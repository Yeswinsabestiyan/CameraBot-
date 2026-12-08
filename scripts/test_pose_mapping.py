"""
Test pose-to-joint mapping with synthetic landmarks (no webcam needed).
Verifies the coordinate transformation and joint limit clipping.
"""
import numpy as np
import mujoco
import os

model_path = os.path.join(os.path.dirname(__file__), "..", "assets", "g1_23dof.xml")
model_path = os.path.abspath(model_path)
model = mujoco.MjModel.from_xml_path(model_path)

# Right arm joints
right_arm_joints = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint"
]

joint_ranges = {}
for name in right_arm_joints:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    joint_ranges[name] = model.jnt_range[jid].copy()

print("=== JOINT LIMITS ===")
for name in right_arm_joints:
    r = joint_ranges[name]
    print(f"  {name}: [{r[0]:.3f}, {r[1]:.3f}] rad ({np.degrees(r[0]):.1f}° to {np.degrees(r[1]):.1f}°)")

# Simulate MediaPipe landmarks for a human with arm at side (neutral)
# MediaPipe coordinates: x=right, y=down, z=forward
class FakeLandmark:
    def __init__(self, x, y, z, visibility=1.0):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.arccos(np.clip(cosine, -1.0, 1.0))

def get_landmark_3d(landmarks, idx):
    lm = landmarks[idx]
    return np.array([lm.x, lm.y, lm.z])

def map_pose_to_joints(landmarks):
    """Convert MediaPipe right arm landmarks to G1 joint angles."""
    RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST = 11, 13, 15

    shoulder = get_landmark_3d(landmarks, RIGHT_SHOULDER)
    elbow = get_landmark_3d(landmarks, RIGHT_ELBOW)
    wrist = get_landmark_3d(landmarks, RIGHT_WRIST)

    se_mp = elbow - shoulder
    ew_mp = wrist - elbow

    # Convert: MP(x=right,y=down,z=forward) -> Robot(x=fwd,y=left,z=up)
    se_robot = np.array([se_mp[2], -se_mp[0], -se_mp[1]])
    ew_robot = np.array([ew_mp[2], -ew_mp[0], -ew_mp[1]])

    se_norm = se_robot / (np.linalg.norm(se_robot) + 1e-6)
    ew_norm = ew_robot / (np.linalg.norm(ew_robot) + 1e-6)

    shoulder_pitch = np.arctan2(se_norm[0], se_norm[2])
    shoulder_roll = np.arctan2(-se_norm[1], se_norm[2])
    shoulder_yaw = np.arctan2(se_norm[1], se_norm[0])

    elbow_angle = calculate_angle(shoulder, elbow, wrist)
    elbow_joint = np.pi - elbow_angle

    wrist_roll = np.arctan2(ew_norm[1], ew_norm[0])

    targets = {}
    targets["right_shoulder_pitch_joint"] = np.clip(shoulder_pitch,
        joint_ranges["right_shoulder_pitch_joint"][0], joint_ranges["right_shoulder_pitch_joint"][1])
    targets["right_shoulder_roll_joint"] = np.clip(shoulder_roll,
        joint_ranges["right_shoulder_roll_joint"][0], joint_ranges["right_shoulder_roll_joint"][1])
    targets["right_shoulder_yaw_joint"] = np.clip(shoulder_yaw,
        joint_ranges["right_shoulder_yaw_joint"][0], joint_ranges["right_shoulder_yaw_joint"][1])
    targets["right_elbow_joint"] = np.clip(elbow_joint,
        joint_ranges["right_elbow_joint"][0], joint_ranges["right_elbow_joint"][1])
    targets["right_wrist_roll_joint"] = np.clip(wrist_roll,
        joint_ranges["right_wrist_roll_joint"][0], joint_ranges["right_wrist_roll_joint"][1])

    return targets

# Test Case 1: Arm at side (neutral)
print("\n=== TEST 1: Arm at side (neutral) ===")
landmarks = [FakeLandmark(0,0,0) for _ in range(33)]
landmarks[11] = FakeLandmark(0.5, 0.3, 0.0)   # Right shoulder
landmarks[13] = FakeLandmark(0.5, 0.5, 0.0)   # Right elbow (straight down)
landmarks[15] = FakeLandmark(0.5, 0.7, 0.0)   # Right wrist (straight down)

targets = map_pose_to_joints(landmarks)
for name in right_arm_joints:
    print(f"  {name}: {targets[name]:.3f} rad ({np.degrees(targets[name]):.1f}°)")

# Test Case 2: Arm forward at shoulder height
print("\n=== TEST 2: Arm forward at shoulder height ===")
landmarks[11] = FakeLandmark(0.5, 0.3, 0.0)   # Right shoulder
landmarks[13] = FakeLandmark(0.7, 0.3, 0.0)   # Right elbow (forward)
landmarks[15] = FakeLandmark(0.9, 0.3, 0.0)   # Right wrist (forward)

targets = map_pose_to_joints(landmarks)
for name in right_arm_joints:
    print(f"  {name}: {targets[name]:.3f} rad ({np.degrees(targets[name]):.1f}°)")

# Test Case 3: Arm raised overhead
print("\n=== TEST 3: Arm raised overhead ===")
landmarks[11] = FakeLandmark(0.5, 0.3, 0.0)   # Right shoulder
landmarks[13] = FakeLandmark(0.5, 0.1, 0.0)   # Right elbow (up)
landmarks[15] = FakeLandmark(0.5, -0.1, 0.0)  # Right wrist (up)

targets = map_pose_to_joints(landmarks)
for name in right_arm_joints:
    print(f"  {name}: {targets[name]:.3f} rad ({np.degrees(targets[name]):.1f}°)")

# Test Case 4: Elbow bent 90 degrees
print("\n=== TEST 4: Elbow bent 90°, arm forward ===")
landmarks[11] = FakeLandmark(0.5, 0.3, 0.0)   # Right shoulder
landmarks[13] = FakeLandmark(0.7, 0.3, 0.0)   # Right elbow
landmarks[15] = FakeLandmark(0.7, 0.5, 0.0)   # Right wrist (down from elbow)

targets = map_pose_to_joints(landmarks)
for name in right_arm_joints:
    print(f"  {name}: {targets[name]:.3f} rad ({np.degrees(targets[name]):.1f}°)")

print("\n=== All tests completed ===")