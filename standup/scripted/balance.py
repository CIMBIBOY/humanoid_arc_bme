"""Joint-space standing balance for the end of the scripted get-up (numpy only; runs on the robot PC as well).

The robot has no height or COM sensor, so the centre of mass is estimated from the joint angles and the IMU: leg forward
kinematics (SONIC's g1_29dof.xml chain, defined here for the whole engine) give both feet in the pelvis frame, the IMU
rotates them into a gravity-aligned heading frame, and the COM is taken as a fixed point in the pelvis frame (measured in
MuJoCo at SONIC's default pose, COM_PELVIS). The controller shifts the ankle (and hip) pitch/roll targets:

    e   = COM - support centre (heading frame, x forward, y left) - E_REF
    ev  = d e / dt (low-passed)
    ankle pitch target += KX * e_x + KV * ev_x        (COM forward -> push the toes down)
    ankle roll  target += -KY * e_y - KVY * ev_y      (sign checked in simulation, see README)
    plus an integral of e (KI) that learns the constant ankle torque the stance needs (offset = torque / kp)
    clipped to +-MAX_SHIFT rad

On top of the stance targets (SONIC's default pose). Gains used with this: legs kp x LEG_GAIN.
"""
import math

import numpy as np

# ----------------------------------------------------------------------------------------------- shared kinematics
# The ONE copy of the leg kinematics of the get-up engine: getup_runner.py, fall_guard.py and player_core.py import it from here.
# Leg chain (SONIC's g1_29dof.xml): per body (pos in parent, quat wxyz or None, joint axis). Pelvis origin is the free-joint frame.
_LEG = {
    "left": [((0, 0.064452, -0.1027), None, (0, 1, 0)), ((0, 0.052, -0.030465), (0.996179, 0, -0.0873386, 0), (1, 0, 0)),
             ((0.025001, 0, -0.12412), None, (0, 0, 1)), ((-0.078273, 0.0021489, -0.17734), (0.996179, 0, 0.0873386, 0), (0, 1, 0)),
             ((0, -9.4445e-05, -0.30001), None, (0, 1, 0)), ((0, 0, -0.017558), None, (1, 0, 0))],
    "right": [((0, -0.064452, -0.1027), None, (0, 1, 0)), ((0, -0.052, -0.030465), (0.996179, 0, -0.0873386, 0), (1, 0, 0)),
              ((0.025001, 0, -0.12412), None, (0, 0, 1)), ((-0.078273, -0.0021489, -0.17734), (0.996179, 0, 0.0873386, 0), (0, 1, 0)),
              ((0, 9.4445e-05, -0.30001), None, (0, 1, 0)), ((0, 0, -0.017558), None, (1, 0, 0))],
}
_SOLE = np.array([(-0.05, 0.025, -0.03), (-0.05, -0.025, -0.03), (0.12, 0.03, -0.03), (0.12, -0.03, -0.03)])  # sphere centres
_SOLE_R = 0.005


def quat_to_rot(q) -> np.ndarray:
    """Rotation matrix of a quaternion.

    Convention: q = (w, x, y, z), scalar FIRST (unitree_hg rt/lowstate imu_state.quaternion, MuJoCo, Isaac); Hamilton product;
    the matrix maps body-frame vectors into the world frame (v_world = R @ v_body), so R[2, :] is world-up in body coordinates and
    R[2, 2] = cos(tilt). The input is normalised; a zero or non-finite norm raises ValueError (callers check imu_valid first)."""
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if not n > 0:
        raise ValueError("zero quaternion")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _axis_rot(axis, a) -> np.ndarray:
    """Rotation by angle a (rad, right-handed) about a unit axis (Rodrigues)."""
    ax = np.asarray(axis, float)
    k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * (k @ k)


def sole_points(q29, side: str) -> np.ndarray:
    """The 4 sole sphere centres of one foot in the pelvis frame (q29 in unitree motor order: legs 0-5 left, 6-11 right)."""
    off = 0 if side == "left" else 6
    R, p = np.eye(3), np.zeros(3)
    for k, (pos, bq, axis) in enumerate(_LEG[side]):
        p = p + R @ np.asarray(pos, float)
        if bq is not None:
            R = R @ quat_to_rot(bq)
        R = R @ _axis_rot(axis, float(q29[off + k]))
    return p + _SOLE @ R.T


# COM of the whole robot in the pelvis frame at SONIC's default pose (MuJoCo model, measured 2026-12-10)
COM_PELVIS = np.array([0.0, 0.0, 0.0])
E_REF = np.array([0.0, 0.0])

ANKLE_P = [4, 10]
ANKLE_R = [5, 11]
HIP_P = [0, 6]
KNEE = [3, 9]
ROLL_CAP = 0.25     # rad: largest knee change of the leg-length roll term (hip and ankle pitch take half each)


class Balancer:
    def __init__(self, kx=6.0, kv=1.2, ky=3.0, kvy=0.6, max_shift=0.5, dt=0.02, com_pelvis=None, e_ref=None, hip_k=0.0, ki=0.0, bias=None,
                 k_roll=0.0, k_roll_d=0.0):
        self.kx, self.kv, self.ky, self.kvy, self.max_shift, self.dt = kx, kv, ky, kvy, max_shift, dt
        # Leg-length roll term (off at 0): in a deep squat the ankle roll has almost no lateral authority, and the PD sag of the
        # more loaded leg tips the pelvis further onto it (2026-12-11 robot runs 235553 / 000639: left hip 0.35 rad behind at 69 Nm,
        # right leg unloading, side fall). Lengthen the leg on the low side and shorten the other: knee -/+ s, hip and ankle
        # pitch +/- s/2 each (keeps hip+knee+ankle pitch, so the soles stay parallel to the pelvis).
        self.k_roll, self.k_roll_d = k_roll, k_roll_d
        self.prev_roll = None
        self.roll_rate = 0.0
        self.roll_scale = 1.0   # multiplies the roll term (the Player sets it when the plan has roll_fade keys; 1.0 = unchanged)
        self.com_b = COM_PELVIS if com_pelvis is None else np.asarray(com_pelvis)
        self.e_ref = E_REF if e_ref is None else np.asarray(e_ref)
        self.hip_k = hip_k
        self.prev = None
        self.ev = np.zeros(2)
        self.ki = ki
        self.integ = np.zeros(2) if bias is None else np.asarray(bias, float).copy()

    def error(self, q29, quat):
        R = quat_to_rot(quat)
        yaw = math.atan2(R[1, 0], R[0, 0])
        Rh = _axis_rot((0, 0, 1), -yaw) @ R  # gravity-aligned, heading frame
        feet = np.vstack([sole_points(q29, "left"), sole_points(q29, "right")]) @ Rh.T
        com = Rh @ self.com_b
        c = feet[:, :2].mean(axis=0)
        return com[:2] - c

    def __call__(self, q29, quat, com_b=None, e_ref=None):
        """Returns the 29-vector of target offsets (rad) to add to the stance pose, and the error (m).
        com_b / e_ref: per-step values from the trajectory file (COM in the pelvis frame and the error at the planned pose)."""
        if com_b is not None:
            self.com_b = np.asarray(com_b)
        if e_ref is not None:
            self.e_ref = np.asarray(e_ref)
        e = self.error(q29, quat) - self.e_ref
        if self.prev is not None:
            v = (e - self.prev) / self.dt
            self.ev = 0.6 * self.ev + 0.4 * v  # ~ 10 Hz low-pass at 50 Hz
        self.prev = e
        d = np.zeros(29)
        self.integ = np.clip(self.integ + self.ki * e * self.dt, -self.max_shift, self.max_shift)  # integral: ankle torque bias
        sp = np.clip(self.kx * e[0] + self.kv * self.ev[0] + self.integ[0], -self.max_shift, self.max_shift)
        sr = np.clip(-self.ky * e[1] - self.kvy * self.ev[1] - self.integ[1], -self.max_shift, self.max_shift)
        d[ANKLE_P] = sp
        d[ANKLE_R] = sr
        if self.hip_k:
            d[HIP_P] = np.clip(self.hip_k * sp, -self.max_shift, self.max_shift)
        if self.k_roll or self.k_roll_d:
            d += self.roll_offsets(quat)
        return d, e

    def roll_offsets(self, quat):
        """29-vector of leg-length offsets from the pelvis roll (positive roll = left side up) and its filtered rate."""
        R = quat_to_rot(quat)
        roll = math.atan2(R[2, 1], R[2, 2])
        if self.prev_roll is not None:
            self.roll_rate = 0.6 * self.roll_rate + 0.4 * (roll - self.prev_roll) / self.dt
        self.prev_roll = roll
        s = float(np.clip(self.k_roll * roll + self.k_roll_d * self.roll_rate, -ROLL_CAP, ROLL_CAP))
        if self.roll_scale != 1.0:
            s *= self.roll_scale
        d = np.zeros(29)
        for side, sg in ((0, 1.0), (1, -1.0)):   # left: roll < 0 (left side low) -> knee extends; right: the opposite
            dk = sg * s
            d[KNEE[side]] += dk
            d[HIP_P[side]] -= dk / 2
            d[ANKLE_P[side]] -= dk / 2
        return d
