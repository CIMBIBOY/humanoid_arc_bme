"""Shared definitions of the BC stand-up student: observation layout, action post-processing, phase clock, numpy reference
network. numpy only (the robot runner can import this file). The authoritative description is INTERFACE.md.

Everything here is a function of constants that also exist in scripted/player_core.py (joint ranges, MAX_RATE, retry logic)
and policy/standup/robot_params.py (joint order, kp/kd); tests/test_interface.py pins them to each other.
"""
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STANDUP = HERE.parent
sys.path.insert(0, str(STANDUP / "scripted"))
sys.path.insert(0, str(STANDUP / "policy"))
from player_core import JOINT_RANGE, LO, HI, MAX_RATE, RETRY_WIN  # noqa: E402
from standup import robot_params as RP  # noqa: E402

N = 29
DT = 0.02
JOINTS = list(RP.JOINTS)
Q0 = np.array(RP.DEFAULT_ANGLES, float)              # SONIC default pose (hand-over target)
KP0 = np.array(RP.KP, float)                          # SONIC kp per joint (= runner SONIC_KP)
KD0 = np.array(RP.KD, float)                          # SONIC kd per joint (= runner SONIC_KD)

# ---- gain groups: the expert's kp schedule is exactly uniform inside these groups (checked on traj/getup_v9.npz)
GROUP_NAMES = ("legs", "waist", "arms", "wrist_roll", "wrist_pitch_yaw")
GROUP_OF = np.zeros(N, int)
GROUP_OF[12:15] = 1
GROUP_OF[[15, 16, 17, 18, 22, 23, 24, 25]] = 2
GROUP_OF[[19, 26]] = 3
GROUP_OF[[20, 21, 27, 28]] = 4
NG = 5
# bounds of the kp multiplier (kp = mult * SONIC kp; kd = sqrt(mult) * SONIC kd). Measured on getup_v9 incl. the retry
# escalation (arms x1.322, waist x0.9875 in the push rows after a retry), rounded outwards; all inside the runner's
# validated bounds kp <= 4 x SONIC_KP, kd <= 2 x SONIC_KD (runner/getup_scripted.py KP_MAX/KD_MAX).
GAIN_LO = np.array([1.0, 3.9, 2.98, 2.38, 1.0])
GAIN_HI = np.array([2.0, 4.0, 4.0, 3.0, 2.4])
GAIN_INIT = np.array([1.0, 4.0, 3.0, 3.0, 1.0])       # first-row gains of the plan (RAMP target of the runner)
KP_MAX_MULT, KD_MAX_MULT = 4.0, 2.0

# ---- phase clock (copies the expert's retry logic; constants of traj/getup_v9.npz)
T_END = 22.48          # plan length in s (1124 rows)
RETRY_ROW = 734
RETRY_MAX = 2
RETRY_FWD_Z = 0.0      # retry when the pelvis x axis points up: -gravity_body[0] > this
HOLD_S = 5.0           # evaluate.py default: episode ends this long after the plan end

# ---- observation layout (INTERFACE.md): H frames, oldest first, then the optional phase block
FRAME_TERMS = (("gyro", 3), ("grav", 3), ("q", N), ("dq", N), ("prev_tgt", N), ("prev_gain", NG))
FRAME_DIM = sum(n for _, n in FRAME_TERMS)           # 98
PHASE_TERMS = (("t_attempt", 1), ("retries", 1))


def frame_offsets():
    o, out = 0, {}
    for k, n in FRAME_TERMS:
        out[k] = (o, o + n)
        o += n
    return out


FRAME_OFF = frame_offsets()


def obs_dim(H, use_phase):
    return H * FRAME_DIM + (2 if use_phase else 0)


def quat_to_gravity(quat):
    """Unit gravity vector in the pelvis frame from the IMU quaternion (w, x, y, z; body -> world): R^T (0, 0, -1)."""
    w, x, y, z = (float(v) for v in quat)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if not n > 0.0:
        raise FloatingPointError("zero or non-finite quaternion")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([-(2 * (x * z - w * y)), -(2 * (y * z + w * x)), -(1 - 2 * (x * x + y * y))])


class PhaseClock:
    """Time since the start of the current attempt, reset exactly where player_core.Player restarts the plan (retry)."""

    def __init__(self):
        self.k = 0          # ticks since the attempt started
        self.retries = 0

    @property
    def t(self):
        return self.k * DT

    @property
    def done(self):
        return self.t >= T_END - 1e-9

    def tick(self, grav_b, first):
        """Call once per control tick BEFORE the observation is built. grav_b: gravity in the body frame."""
        if not first:
            self.k += 1
        i = int(round(self.t / DT))
        if RETRY_ROW <= i <= RETRY_ROW + RETRY_WIN and self.retries < RETRY_MAX and -float(grav_b[0]) > RETRY_FWD_Z:
            self.retries += 1
            self.k = 0
        return self.t


def postprocess(raw_tgt, raw_gain, prev_tgt):
    """Raw network outputs (targets in rad, kp multipliers per group) -> (target[29], kp[29], kd[29]) to send.
    Same clipping as player_core.Player.step: range minus 0.02 rad, then MAX_RATE per tick against the previous SENT target;
    a final range clip keeps the target inside the range even if the previous one was outside (start pose).
    Raises FloatingPointError on non-finite input (the runner treats that as 'nonfinite')."""
    raw_tgt = np.asarray(raw_tgt, float)
    raw_gain = np.asarray(raw_gain, float)
    prev_tgt = np.asarray(prev_tgt, float)
    if raw_tgt.shape != (N,) or raw_gain.shape != (NG,) or prev_tgt.shape != (N,):
        raise ValueError("bad shapes")
    if not (np.isfinite(raw_tgt).all() and np.isfinite(raw_gain).all() and np.isfinite(prev_tgt).all()):
        raise FloatingPointError("non-finite action")
    tgt = np.clip(raw_tgt, LO, HI)
    tgt = np.clip(tgt, prev_tgt - MAX_RATE, prev_tgt + MAX_RATE)
    tgt = np.clip(tgt, LO, HI)
    g = np.clip(raw_gain, GAIN_LO, GAIN_HI)
    gm = g[GROUP_OF]
    return tgt, KP0 * gm, KD0 * np.sqrt(gm), g


class ObsBuilder:
    """Streaming observation: call update() once per tick with the measurements and what was sent last tick."""

    def __init__(self, H=3, use_phase=True):
        self.H, self.use_phase = H, use_phase
        self.frames = []
        self.clock = PhaseClock()
        self.first = True

    def update(self, q, dq, quat, gyro, prev_tgt=None, prev_gain=None):
        q, dq, gyro = (np.asarray(v, float) for v in (q, dq, gyro))
        if not (np.isfinite(q).all() and np.isfinite(dq).all() and np.isfinite(gyro).all() and np.isfinite(np.asarray(quat, float)).all()):
            raise FloatingPointError("non-finite measurement")
        if q.shape != (N,) or dq.shape != (N,) or gyro.shape != (3,):
            raise ValueError("bad shapes")
        g = quat_to_gravity(quat)
        if self.first:
            prev_tgt, prev_gain = q.copy(), GAIN_INIT.copy()
        fr = np.concatenate([gyro, g, q, dq, np.asarray(prev_tgt, float), np.asarray(prev_gain, float)]).astype(np.float32)
        t = self.clock.tick(g, self.first)
        if self.first:
            self.frames = [fr] * self.H
            self.first = False
        else:
            self.frames = self.frames[1:] + [fr]
        parts = list(self.frames)
        if self.use_phase:
            parts.append(np.array([min(t, T_END), self.clock.retries], np.float32))
        return np.concatenate(parts).astype(np.float32)


class NumpyMLP:
    """Reference forward pass of the exported network (weights from the npz written by train.py / export.py)."""

    def __init__(self, path_or_dict):
        z = path_or_dict if isinstance(path_or_dict, dict) else dict(np.load(path_or_dict, allow_pickle=False))
        self.z = {k: np.asarray(v) for k, v in z.items()}
        self.H = int(self.z["H"])
        self.use_phase = bool(int(self.z["use_phase"]))
        self.nl = int(self.z["n_layers"])
        self.mean, self.std = self.z["mean"].astype(np.float64), self.z["std"].astype(np.float64)
        self.t_mean, self.t_std = self.z["t_mean"].astype(np.float64), self.z["t_std"].astype(np.float64)
        self.W = [self.z[f"W{i}"].astype(np.float64) for i in range(self.nl)]
        self.b = [self.z[f"b{i}"].astype(np.float64) for i in range(self.nl)]

    def raw(self, obs):
        """obs [D] float32 raw -> (raw target [29] rad, raw gain multipliers [5], already inside GAIN_LO..HI)."""
        x = (np.asarray(obs, np.float64) - self.mean) / self.std
        for i in range(self.nl):
            x = self.W[i] @ x + self.b[i]
            if i < self.nl - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))   # ELU
        tgt = self.t_mean + self.t_std * x[:N]
        g = GAIN_LO + (GAIN_HI - GAIN_LO) * np.clip((x[N:N + NG] + 1.0) * 0.5, 0.0, 1.0)
        return tgt, g


class StudentController:
    """Complete reference controller (numpy): measurements -> target/kp/kd. A runner implements exactly this."""

    def __init__(self, model):
        self.model = model if isinstance(model, NumpyMLP) else NumpyMLP(model)
        self.ob = ObsBuilder(self.model.H, self.model.use_phase)
        self.prev_tgt = None
        self.prev_gain = None

    def step(self, q, dq, quat, gyro):
        obs = self.ob.update(q, dq, quat, gyro, self.prev_tgt, self.prev_gain)
        if self.prev_tgt is None:
            self.prev_tgt = np.asarray(q, float).copy()
        raw_t, raw_g = self.model.raw(obs)
        tgt, kp, kd, g = postprocess(raw_t, raw_g, self.prev_tgt)
        self.prev_tgt, self.prev_gain = tgt, g
        return {"q": tgt, "kp": kp, "kd": kd, "gain": g, "obs": obs, "done": self.ob.clock.done, "retries": self.ob.clock.retries,
                "t_attempt": self.ob.clock.t}
