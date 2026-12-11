"""Shared, Isaac-free pieces of the hand-over harness: SONIC's gains and default angles, the 'get-up finished' check (robot-measurable
signals only: joint angles/velocities, IMU quaternion and gyro), and the FK pelvis-height estimate. Thresholds: PROTOCOL.md section 2."""

from __future__ import annotations

import math
import os
import sys

import numpy as np

# directory that CONTAINS the package humanoid_arc_bme (the submodule checkout); ARC_BME_DIR overrides the Ramszesz default
sys.path.insert(0, os.environ.get("ARC_BME_DIR", "/var/lib/sim-cache/work/humanoid_arc/humanoid_arc_bme"))

# gear_sonic_deploy policy_parameters.hpp (motor order): default_angles, kps, kds
SONIC_DEFAULT = np.array([-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0,
                          0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0])
_W = 10 * 2.0 * 3.1415926535
_ARM = {"5020": 0.003609725, "7520_14": 0.010177520, "7520_22": 0.025101925, "4010": 0.00425}
_TYPES = (["7520_22", "7520_22", "7520_14", "7520_22", "5020", "5020"] * 2 + ["7520_14", "5020", "5020"]
          + ["5020", "5020", "5020", "5020", "5020", "4010", "4010"] * 2)
_X2 = {4, 5, 10, 11, 13, 14}
SONIC_KP = np.array([(2.0 if i in _X2 else 1.0) * _ARM[t] * _W * _W for i, t in enumerate(_TYPES)])
SONIC_KD = np.array([(2.0 if i in _X2 else 1.0) * 4.0 * _ARM[t] * _W for i, t in enumerate(_TYPES)])
SONIC_STAND_PELVIS_Z = 0.788          # measured pelvis height of SONIC's own stance in Isaac: knees nearly STRAIGHT, not its default angles
# FK calibration: pelvis 0.792 m above the floor with all joints zero (the runner's MuJoCo FK and the asset's spawn height 0.793 m agree).
# This gives 0.757 m at SONIC's default angles, the same as the runner's FK (standup_overnight/runner). Until 01:40 2026-12-11 this file
# calibrated to 0.788 m AT the default angles: wrong by 3.1 cm (0.788 is SONIC's straighter-legged stance).
PELVIS_Z_ZERO_JOINTS = 0.792
LEGS = list(range(12))

# 'get-up finished' thresholds (PROTOCOL.md section 2); every one must hold continuously for HOLD_S
THRESH = {
    "tilt_deg_max": 3.0,          # IMU tilt (angle of the pelvis z axis from vertical); 4.5 deg lean swung to 22-28 deg (hf5)
    "gyro_max": 0.25,             # rad/s, norm of the pelvis gyro
    "dq_max": 0.3,                # rad/s, largest LOW-PASSED (0.1 s) joint speed, legs + waist (15 motors)
    "dq_max_arms": 0.6,           # rad/s, the same for the 14 arm motors (measured 0.1-0.38 rad/s raw max over all 29 motors on a pinned, still robot; which joints was not logged)
    "height_min": 0.70,           # m, FK pelvis height (feet flat); SONIC default angles 0.757, knees +0.1 rad 0.746 (runner's scale)
    "leg_err_max": 0.15,          # rad, largest leg joint distance from SONIC's default angles
    "hold_s": 0.5,
}


def tilt_deg(quat) -> float:
    w, x, y, z = (float(v) for v in quat)
    return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))))


def _rot(quat) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


_ANKLE_H = None


def fk_pelvis_height(q, quat) -> float:
    """Pelvis height estimated from joint angles and the IMU (no truth): -(lowest ankle z in the world-aligned pelvis frame) + ankle height,
    the ankle height calibrated so all joints zero gives 0.792 m (=> 0.757 m at SONIC's default angles)."""
    global _ANKLE_H
    from humanoid_arc_bme.onboard.g1_layout import MOTOR_JOINTS
    from humanoid_arc_bme.onboard.sensors.own_body import link_poses   # (moved there from nav/footprint_guard.link_pose on main)

    def low_ankle(qq, R):
        poses = link_poses(dict(zip(MOTOR_JOINTS, [float(v) for v in qq])))
        return min(float((R @ poses[f"{s}_ankle_roll_link"][1])[2]) for s in ("left", "right"))
    if _ANKLE_H is None:
        _ANKLE_H = PELVIS_Z_ZERO_JOINTS + low_ankle(np.zeros(29), np.eye(3))
    R = _rot(quat)
    return _ANKLE_H - low_ankle(q, R)


class FinishedCheck:
    """Feed it every control tick; `.ok` turns True once all thresholds have held for hold_s. `.last` has the current values."""

    def __init__(self, thresh: dict | None = None):
        self.th = {**THRESH, **(thresh or {})}
        self.since = None
        self.ok = False
        self.last: dict = {}
        self.dq_f = None                                         # low-passed joint speed (EMA, alpha 0.2 at 50 Hz = ~0.1 s)

    def update(self, t: float, q, dq, quat, gyro) -> bool:
        q, dq = np.asarray(q, float), np.asarray(dq, float)
        self.dq_f = dq.copy() if self.dq_f is None else self.dq_f + 0.2 * (dq - self.dq_f)
        v = {"tilt_deg": tilt_deg(quat), "gyro": float(np.linalg.norm(gyro)), "dq_max": float(np.max(np.abs(self.dq_f[:15]))),
             "dq_max_arms": float(np.max(np.abs(self.dq_f[15:]))), "dq_raw_max": float(np.max(np.abs(dq))),
             "height": fk_pelvis_height(q, quat), "leg_err": float(np.max(np.abs(q[LEGS] - SONIC_DEFAULT[LEGS])))}
        good = (v["tilt_deg"] <= self.th["tilt_deg_max"] and v["gyro"] <= self.th["gyro_max"] and v["dq_max"] <= self.th["dq_max"] and v["dq_max_arms"] <= self.th["dq_max_arms"]
                and v["height"] >= self.th["height_min"] and v["leg_err"] <= self.th["leg_err_max"])
        v["good"] = good
        self.last = v
        if not good:
            self.since = None
        elif self.since is None:
            self.since = t
        self.ok = good and t - self.since >= self.th["hold_s"]
        return self.ok


def root_height(q, pitch: float = 0.0) -> float:
    """Pelvis z that puts the lower ankle where it is in SONIC's measured stance, + 5 mm (root pitched by `pitch` about y)."""
    quat = (math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0)
    return fk_pelvis_height(q, quat) + 0.005
