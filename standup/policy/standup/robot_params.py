"""G1 29-DoF parameters for the get-up policy. Pure Python (no Isaac import), shared by the Isaac env, the MuJoCo
sim-to-sim check and the ONNX export.

Sources (read 2026-12-11):
- joint order, default standing angles, kp/kd: gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp
  (the SONIC deploy; arrays are in hardware = MuJoCo order).
- effort limits: gear_sonic_deploy/g1/g1_29dof_with_hand.xml actuatorfrcrange (hip 88, knee 139, ankle 50, waist yaw 88,
  waist roll/pitch 50, arm 25, wrist pitch/yaw 5 Nm).
- velocity limits: motor class (7520-22: 20 rad/s, 7520-14: 32, 5020: 37, 4010: 22), Unitree URDF values.
"""

import math

# Hardware (= MuJoCo = SONIC deploy) joint order. The policy reads and writes joints in THIS order.
JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

# SONIC default standing pose (policy_parameters.hpp default_angles), hardware order.
DEFAULT_ANGLES = [
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    0.0, 0.0, 0.0,
    0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
    0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
]

_W = 10 * 2.0 * math.pi
_ARM = {"5020": 0.003609725, "7520_14": 0.010177520, "7520_22": 0.025101925, "4010": 0.00425}
_KP = {k: a * _W * _W for k, a in _ARM.items()}
_KD = {k: 2.0 * 2.0 * a * _W for k, a in _ARM.items()}

# motor type per joint and multiplier (ankles / waist roll+pitch: two 5020 motors, the deploy doubles kp and kd)
_MOTOR = (
    [("7520_22", 1), ("7520_22", 1), ("7520_14", 1), ("7520_22", 1), ("5020", 2), ("5020", 2)] * 2
    + [("7520_14", 1), ("5020", 2), ("5020", 2)]
    + [("5020", 1)] * 5 + [("4010", 1)] * 2
    + [("5020", 1)] * 5 + [("4010", 1)] * 2
)
KP = [_KP[m] * n for m, n in _MOTOR]
KD = [_KD[m] * n for m, n in _MOTOR]
ARMATURE = [_ARM[m] * n for m, n in _MOTOR]

EFFORT = [88, 88, 88, 139, 50, 50] * 2 + [88, 50, 50] + [25, 25, 25, 25, 25, 5, 5] * 2
_VEL = {"7520_22": 20.0, "7520_14": 32.0, "5020": 37.0, "4010": 22.0}
VELOCITY = [_VEL[m] for m, _ in _MOTOR]

# Lying pose the episodes start from (before random offsets): legs straight, arms along the body.
LYING_ANGLES = [
    0.0, 0.0, 0.0, 0.05, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.05, 0.0, 0.0,
    0.0, 0.0, 0.0,
    0.0, 0.15, 0.0, 0.2, 0.0, 0.0, 0.0,
    0.0, -0.15, 0.0, 0.2, 0.0, 0.0, 0.0,
]

CONTROL_DT = 0.02   # 50 Hz policy, like SONIC
SIM_DT = 0.005      # 200 Hz physics, PD evaluated every physics step
ACTION_SCALE = 0.5  # rad per action unit
ACTION_CLIP = 5.0   # |a| <= 5 -> +-2.5 rad from the default pose (then clamped to joint limits)
ACTION_EMA = 0.4    # q_target = q_target_prev + EMA * (default + scale * a - q_target_prev)
HISTORY = 5         # observation frames
TARGET_PELVIS_Z = 0.755  # measured: soles flat at DEFAULT_ANGLES -> pelvis 0.757 m (MuJoCo FK)

if __name__ == "__main__":
    for j, d, kp, kd, e, v in zip(JOINTS, DEFAULT_ANGLES, KP, KD, EFFORT, VELOCITY):
        print(f"{j:28s} def {d:+.3f} kp {kp:7.2f} kd {kd:5.2f} effort {e:4d} vel {v:4.0f}")

# Narrower joint-TARGET ranges used by the action (on top of URDF limits -0.02). From r9 on.
# hip yaw: r7/r8 learned to stand with a hip yaw twisted 2.4 rad; waist: SONIC safety yaml limits (yaw 0.524, roll/pitch 0.262).
TARGET_LIMITS = {
    "left_hip_yaw_joint": (-0.6, 0.6), "right_hip_yaw_joint": (-0.6, 0.6),
    "waist_yaw_joint": (-0.5, 0.5), "waist_roll_joint": (-0.25, 0.25), "waist_pitch_joint": (-0.25, 0.25),
}
