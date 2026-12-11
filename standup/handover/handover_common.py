"""Shared, Isaac-free pieces of the hand-over harness: SONIC's gains and default angles, the 'get-up finished' check (robot-measurable
signals only: joint angles/velocities, IMU quaternion and gyro), and the FK pelvis-height estimate.

The gate definition is NOT defined here: it is `runner/gate_spec.py` (one source for the runner, this harness, the MuJoCo tools and
the docs), and the FK is the runner's `estimate_height` (MuJoCo check, N = 300 random leg poses: within 7 mm below the collision
geometry's true pelvis height; the previous harness-only FK read up to 39 mm too low at legs +-0.15 rad). Thresholds: PROTOCOL.md section 2."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

# directory that CONTAINS the package humanoid_arc_bme (the submodule checkout); ARC_BME_DIR overrides the Ramszesz default
sys.path.insert(0, os.environ.get("ARC_BME_DIR", "/var/lib/sim-cache/work/humanoid_arc/humanoid_arc_bme"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "runner"))
import gate_spec as GS  # noqa: E402
import getup_runner as _R  # noqa: E402  (FK only; numpy-only import)

SONIC_DEFAULT = GS.SONIC_DEFAULT

_W = 10 * 2.0 * 3.1415926535
_ARM = {"5020": 0.003609725, "7520_14": 0.010177520, "7520_22": 0.025101925, "4010": 0.00425}
_TYPES = (["7520_22", "7520_22", "7520_14", "7520_22", "5020", "5020"] * 2 + ["7520_14", "5020", "5020"]
          + ["5020", "5020", "5020", "5020", "5020", "4010", "4010"] * 2)
_X2 = {4, 5, 10, 11, 13, 14}
SONIC_KP = np.array([(2.0 if i in _X2 else 1.0) * _ARM[t] * _W * _W for i, t in enumerate(_TYPES)])
SONIC_KD = np.array([(2.0 if i in _X2 else 1.0) * 4.0 * _ARM[t] * _W for i, t in enumerate(_TYPES)])
SONIC_STAND_PELVIS_Z = 0.788          # measured pelvis height of SONIC's own stance in Isaac: knees nearly STRAIGHT, not its default angles
PELVIS_Z_ZERO_JOINTS = 0.792        # all joints zero (asset spawn height 0.793); the runner FK gives 0.7919, the MuJoCo geometry 0.7923
LEGS = list(range(12))

G = GS.GATE
# 'get-up finished' thresholds (PROTOCOL.md section 2, generated from gate_spec); every one must hold continuously for HOLD_S
THRESH = {
    "tilt_deg_max": G.tilt_deg,
    "gyro_max": G.gyro_rad_s,
    "dq_max": G.dq_legs_rad_s,          # rad/s, largest LOW-PASSED joint speed, legs + waist (15 motors)
    "dq_max_arms": G.dq_arms_rad_s,     # the 14 arm motors
    "height_min": G.height_m,
    "leg_err_max": G.leg_err_rad,
    "waist_err_max": G.waist_err_rad,
    "arm_err_max": G.arm_err_rad,
    "dq_lowpass": G.dq_lowpass,
    "hold_s": G.hold_s,
}


def tilt_deg(quat) -> float:
    w, x, y, z = (float(v) for v in quat)
    return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))))


def fk_pelvis_height(q, quat) -> float:
    """Pelvis height estimated from joint angles and the IMU (no truth): the runner's FK (sole spheres of SONIC's g1_29dof.xml)."""
    return _R.estimate_height(q, quat)[0]


class FinishedCheck:
    """Feed it every 50 Hz control tick; `.ok` turns True once all thresholds have held for hold_s. `.last` has the current values."""

    def __init__(self, thresh: dict | None = None):
        self.th = {**THRESH, **(thresh or {})}
        t = self.th
        self.spec = GS.GateSpec(tilt_deg=t["tilt_deg_max"], gyro_rad_s=t["gyro_max"], dq_legs_rad_s=t["dq_max"],
                                dq_arms_rad_s=t["dq_max_arms"], dq_lowpass=t["dq_lowpass"], height_m=t["height_min"],
                                leg_err_rad=t["leg_err_max"], waist_err_rad=t["waist_err_max"], arm_err_rad=t["arm_err_max"],
                                hold_s=t["hold_s"])
        self.since = None
        self.ok = False
        self.last: dict = {}
        self.dq_f = None

    def update(self, t: float, q, dq, quat, gyro) -> bool:
        q, dq = np.asarray(q, float), np.asarray(dq, float)
        self.dq_f = GS.lowpass(self.dq_f, dq, self.spec.dq_lowpass)
        v = GS.gate_values(self.dq_f, q, gyro, tilt_deg(quat), fk_pelvis_height(q, quat))
        v["dq_raw_max"] = float(np.max(np.abs(dq)))
        v["good"] = GS.gate_good(self.spec, v)
        # old key names (summ.py, plots, result JSONs)
        v.update({"tilt_deg": v["tilt"], "dq_max": v["dq_legs"], "dq_max_arms": v["dq_arms"]})
        self.last = v
        if not v["good"]:
            self.since = None
        elif self.since is None:
            self.since = t
        self.ok = v["good"] and t - self.since >= self.spec.hold_s
        return self.ok


def root_height(q, pitch: float = 0.0) -> float:
    """Pelvis z that puts the lower ankle where it is in SONIC's measured stance, + 5 mm (root pitched by `pitch` about y)."""
    quat = (math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0)
    return fk_pelvis_height(q, quat) + 0.005
