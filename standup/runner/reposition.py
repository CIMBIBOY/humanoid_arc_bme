"""Reposition phase of the demo path: the robot lies on its back (placed by people, limbs anywhere), the get-up plan expects its limbs
at row 0 (`q_ref[0]`). Before the plan starts the runner moves EVERY joint slowly from where it is to row 0. Numpy only.

Why a phase of its own: the plan itself blends from the measured pose to row 0 in 1 s at full gains (player_core START_BLEND_S) and
was validated from row-0-plus-noise (+-0.15 rad); a limb that a person left 1 rad off would be flung there in 1 s. Here the
motion is rate-limited (peak joint speed `max_rate`), at low gains (`gain_scale` x the row-0 gains), bounded in time, and aborted
if the body starts to move on the floor.

Invariants (tests/test_reposition.py; MuJoCo evidence of 2026-12-11, N = 200):
  R1  the get-up only ever starts from a robot lying on its BACK: gravity in the pelvis frame within SUPINE_CONE_DEG of -x
      (front and side are refused with a message saying which, `orientation_refusal`);
  R2  the commanded target is continuous (starts at the last command) and its speed never exceeds `max_rate` (cubic smoothstep, peak =
      1.5 x mean; the duration is set from the largest distance), whatever the distance;
  R3  bounded time: profile <= max_profile_s, settling <= settle_max_s, gain ramp gain_ramp_s;
  R4  the phase ends only (a) with every joint within tol_rad of row 0 and slow, or (b) after the time bound with every joint within
      tol_hard_rad; both are inside the start errors v9 was validated from (MuJoCo starts: 0.50 rad median, 0.69 max, measured
      over 200 conditions: the lying arms sag and press on the floor, so row 0 is never met exactly); else it aborts and the robot is
      damped (it is lying: safe);
  R5  the body must not roll: the gravity direction in the body frame moving more than roll_abort_deg from where it was at the start,
      leaving the cone by more than 10 deg, or |gyro| above gyro_abort for gyro_ticks ticks -> abort (damping, the robot is lying).
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

SUPINE_CONE_DEG = 25.0
# why 25: the v9 get-up was validated (MuJoCo, Isaac) from a lying pose with pitch -90 +-5.7 deg and roll +-8.6 deg, i.e. gravity within
# 12 deg of -x of the pelvis; 25 deg is about twice that and still far from the side (90) and the front (180).


def _rot(q):
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if not n > 0:
        raise ValueError("zero quaternion")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def gravity_body(quat) -> np.ndarray:
    """Unit gravity direction in the pelvis (IMU) frame: R^T (0, 0, -1)."""
    return _rot(quat).T @ np.array([0.0, 0.0, -1.0])


def supine_angle_deg(quat) -> float:
    """Angle between the gravity direction in the pelvis frame and -x (on the back: gravity runs along -x of the pelvis). NaN if the
    quaternion is unusable."""
    try:
        g = gravity_body(quat)
    except ValueError:
        return float("nan")
    c = float(-g[0])
    return math.degrees(math.acos(max(-1.0, min(1.0, c)))) if math.isfinite(c) else float("nan")


def orientation_refusal(quat, cone_deg: float = SUPINE_CONE_DEG) -> str | None:
    """None if the robot lies on its back (inside the cone), else the sentence for the operator."""
    a = supine_angle_deg(quat)
    if not math.isfinite(a):
        return "the IMU orientation is unusable"
    if a <= cone_deg:
        return None
    g = gravity_body(quat)
    if g[0] > 0.7:
        where = "on its FRONT (face down): turn it onto its back"
    elif abs(g[1]) > 0.7:
        where = f"on its {'LEFT' if g[1] > 0 else 'RIGHT'} SIDE: turn it onto its back"
    elif g[2] < -0.7 or g[2] > 0.7:
        where = "upright / standing or hanging, not lying: the demo get-up starts from the floor"
    else:
        where = "not flat on its back"
    return f"the robot is {where} (gravity is {a:.0f} deg from straight through its back; the limit is {cone_deg:.0f} deg)"


@dataclasses.dataclass(frozen=True)
class RepositionCfg:
    gain_scale: float = 0.5        # kp = gain_scale x the plan's row-0 kp (arms 1.5x SONIC, waist 2x, legs 0.5x), kd = sqrt(scale) x row-0 kd
    max_rate: float = 0.5          # rad/s, PEAK joint speed of the largest mover (cubic smoothstep: peak = 1.5 x mean)
    min_time_s: float = 2.0
    max_profile_s: float = 12.0    # a distance that would need longer is refused at the start
    settle_max_s: float = 3.0      # after the profile: time to get within tol_rad
    tol_rad: float = 0.25          # measured (MuJoCo, 200 randomised starts): the plan's validated start is 0.50 rad median / 0.69 max from row 0
    tol_hard_rad: float = 0.35     # (arms rest on the floor and sag/press there, 0.15-0.2 rad at the shoulders at any gain). Both inside that envelope.
    dq_arrive: float = 0.25        # rad/s: all joints slower than this on arrival
    gain_ramp_s: float = 0.5       # gains from the reposition gains to the plan's row-0 gains with the target held at row 0
    roll_abort_deg: float = 25.0   # measured (MuJoCo, 193 completed repositions): the body tilts 4 deg median, 13 deg p95, 19 deg max as limbs move
    cone_margin_deg: float = 10.0
    gyro_abort: float = 1.5        # rad/s; completed repositions peak at 0.12 median, 1.06 max
    gyro_ticks: int = 3


class Repositioner:
    """One reposition. step() once per control tick with a fresh sample; returns dict(q, kp, kd, state, why)."""

    def __init__(self, q_from, q_goal, kp_goal, kd_goal, quat0, cfg: RepositionCfg = RepositionCfg(), t0: float = 0.0):
        self.cfg = cfg
        self.q_from, self.q_goal = np.asarray(q_from, float).copy(), np.asarray(q_goal, float).copy()
        self.kp_goal, self.kd_goal = np.asarray(kp_goal, float).copy(), np.asarray(kd_goal, float).copy()
        self.t0 = float(t0)
        self.g0 = gravity_body(quat0)
        dist = float(np.max(np.abs(self.q_goal - self.q_from)))
        self.T = max(cfg.min_time_s, 1.5 * dist / cfg.max_rate)
        self.too_far = self.T > cfg.max_profile_s
        self.kp_low = cfg.gain_scale * self.kp_goal
        self.kd_low = math.sqrt(cfg.gain_scale) * self.kd_goal
        self.t_gains: float | None = None      # when the gain ramp started
        self.gyro_bad = 0
        self.max_roll_deg = 0.0
        self.max_gyro = 0.0
        self.max_err = dist

    def err(self, q):
        e = np.abs(np.asarray(q, float) - self.q_goal)
        return float(e.max()), e

    def worst(self, q, k=3):
        _, e = self.err(q)
        return [(int(i), float(e[i])) for i in np.argsort(-e)[:k]]

    def target(self, t):
        tau = min(1.0, max(0.0, (t - self.t0) / self.T))
        s = 3 * tau * tau - 2 * tau ** 3
        return self.q_from + s * (self.q_goal - self.q_from)

    def _result(self, q, kp, kd, state, why=""):
        return {"q": q, "kp": kp, "kd": kd, "state": state, "why": why}

    def step(self, t, q, dq, quat, gyro) -> dict:
        c = self.cfg
        tgt = self.target(t)
        kp, kd = self.kp_low, self.kd_low
        # R5: the body must not move on the floor
        try:
            g = gravity_body(quat)
        except ValueError:
            return self._result(tgt, kp, kd, "abort", "the IMU orientation is unusable")
        roll = math.degrees(math.acos(max(-1.0, min(1.0, float(g @ self.g0)))))
        self.max_roll_deg = max(self.max_roll_deg, roll)
        gy = float(np.linalg.norm(gyro))
        self.max_gyro = max(self.max_gyro, gy)
        self.gyro_bad = self.gyro_bad + 1 if gy > c.gyro_abort else 0
        sup = supine_angle_deg(quat)
        if roll > c.roll_abort_deg:
            return self._result(tgt, kp, kd, "abort", f"the body rolled {roll:.1f} deg on the floor (limit {c.roll_abort_deg:g})")
        if not sup <= SUPINE_CONE_DEG + c.cone_margin_deg:
            return self._result(tgt, kp, kd, "abort", f"the body left the back-lying cone ({sup:.0f} deg)")
        if self.gyro_bad >= c.gyro_ticks:
            return self._result(tgt, kp, kd, "abort", f"the body turns at {gy:.2f} rad/s (limit {c.gyro_abort:g})")
        e, _ = self.err(q)
        self.max_err = e
        t_end = self.t0 + self.T
        if t < t_end - 1e-9:
            return self._result(tgt, kp, kd, "moving")
        slow = float(np.max(np.abs(dq))) <= c.dq_arrive
        if self.t_gains is None:
            if e <= c.tol_rad and slow:
                self.t_gains = t
            elif t - t_end > c.settle_max_s:
                if e <= c.tol_hard_rad:
                    self.t_gains = t
                else:
                    w = ", ".join(f"joint {i} off by {d:.2f} rad" for i, d in self.worst(q))
                    return self._result(tgt, kp, kd, "abort", f"did not reach row 0 within {c.settle_max_s:g} s after the motion ({w})")
            else:
                return self._result(tgt, kp, kd, "moving")
        r = min(1.0, (t - self.t_gains) / c.gain_ramp_s)
        kp = self.kp_low + r * (self.kp_goal - self.kp_low)
        kd = self.kd_low + r * (self.kd_goal - self.kd_low)
        return self._result(tgt, kp, kd, "arrived" if r >= 1.0 else "gains")
