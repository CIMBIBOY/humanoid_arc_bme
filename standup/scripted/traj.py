"""Keyframe trajectory representation and playback in gsim.Sim.

A trajectory is a list of keyframes (t_end, q29, gain29): the joint target moves from the previous keyframe's pose to
q29 between the previous t_end and this t_end (cosine blend), with the kp multiplier gain29 (applied to SONIC kp; kd is
scaled by sqrt(gain) so the damping ratio stays the same). The first segment starts from the measured joint angles.
Reduced keyframe parameters (symmetric, mirrored left/right): see VARS.
"""
import math
import numpy as np
from gsim import J, DEFAULT, EFF

VARS = ["hip_pitch", "hip_roll", "knee", "ankle_pitch", "waist_pitch", "shoulder_pitch", "shoulder_roll", "elbow", "wrist_pitch"]


def sym_pose(v, base=None):
    q = np.zeros(29) if base is None else np.array(base, float).copy()
    for name, val in zip(VARS, v):
        if name.startswith("waist"):
            q[J[name]] = val
            continue
        q[J["left_" + name]] = val
        q[J["right_" + name]] = -val if ("roll" in name or "yaw" in name) else val
    return q


def to_vars(q):
    return np.array([q[J[n]] if n.startswith("waist") else q[J["left_" + n]] for n in VARS])


def gain_profile(leg=1.0, arm=1.0, waist=1.0, wrist=1.0):
    g = np.ones(29)
    g[0:12] = leg
    g[12:15] = waist
    g[15:29] = arm
    g[[20, 21, 27, 28]] = wrist
    return g


def target_at(keys, t, q_start):
    """Joint target and gain at time t (keys = [(t_end, q, gain), ...])."""
    t0, q0 = 0.0, q_start
    for (t1, q1, g) in keys:
        if t < t1:
            a = (t - t0) / max(t1 - t0, 1e-6)
            a = 0.5 - 0.5 * math.cos(math.pi * a)
            return (1 - a) * q0 + a * q1, g
        t0, q0 = t1, q1
    return keys[-1][1], keys[-1][2]


def play(sim, keys, t_from=0.0, t_to=None, q_start=None, log=None, on_step=None):
    """Run the keyframes on sim from t_from to t_to (s). Returns per-step summary arrays in log (dict of lists)."""
    t_to = keys[-1][0] if t_to is None else t_to
    q_start = sim.q() if q_start is None else q_start
    n = int(round((t_to - t_from) / 0.02))
    for i in range(n):
        t = t_from + i * 0.02
        tgt, g = target_at(keys, t, q_start)
        st = sim.step(tgt, gain=g, dgain=np.sqrt(g))
        if log is not None:
            log.setdefault("t", []).append(t)
            log.setdefault("z", []).append(sim.pelvis_z())
            log.setdefault("tilt", []).append(sim.tilt_deg())
            log.setdefault("fmax", []).append(st["fmax"])
            log.setdefault("fbody", []).append(st["fbody"])
            log.setdefault("taufrac", []).append(st["taufrac"])
            log.setdefault("tau_abs", []).append(np.abs(sim.tau) / EFF)
            log.setdefault("jv", []).append(float(np.abs(sim.dq()).max()))
        if on_step is not None:
            on_step(sim, t)
    return q_start
