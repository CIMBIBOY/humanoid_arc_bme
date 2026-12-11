"""Quasi-static feed-forward for the stance (balancer-on) rows of a trajectory.

For every STRIDE-th stance row the planned pose is placed on its feet in the nominal MuJoCo model and held for HOLD_S
with the row's PD gains plus the balancer; the steady joint error (planned - measured) on the load-bearing joints
(hip pitch/roll, knee, waist roll/pitch) is the offset, refined over ITERS holds. Offsets are interpolated over rows and
added to q_ref. Ankles are left to the balancer. Unlike time-domain ILC this does not depend on how the robot got there.
"""
import numpy as np
import mujoco

from gsim import Sim, place_on_feet, stance_calib
from balance import Balancer

MASK = np.zeros(29)
MASK[[0, 1, 3, 6, 7, 9, 13, 14]] = 1.0
STRIDE, HOLD_S, ITERS = 10, 1.2, 3
_CACHE = {}  # per-process memo: (pose, gain) -> offset


def hold_error(sim, pose, gain, off, bal_gains):
    m, d = sim.m, sim.d
    mujoco.mj_resetData(m, d)
    place_on_feet(m, d, sim.qadr, pose)
    d.qpos[2] += 0.003
    mujoco.mj_forward(m, d)
    cb, er = stance_calib(sim, pose)
    b = Balancer(com_pelvis=cb, e_ref=er, **bal_gains)
    n = int(HOLD_S / 0.02)
    errs = []
    for i in range(n):
        o, _ = b(sim.q(), d.qpos[3:7].copy(), cb, er)
        sim.step(pose + off + o, gain=gain, dgain=np.sqrt(gain))
        if i >= n // 2:
            errs.append(pose - sim.q())
    return np.mean(errs, 0), sim.pelvis_z()


def compute(q_ref, gain, bal, bal_gains):
    sim = Sim()
    bg = {k: bal_gains[k] for k in ("kx", "kv", "ky", "kvy")}
    bg["max_shift"] = bal_gains.get("max_shift", 0.5)
    rows = [i for i in range(len(q_ref)) if bal[i] > 0]
    if not rows:
        return np.zeros_like(q_ref), {}
    sample = rows[::STRIDE] + ([rows[-1]] if rows[-1] not in rows[::STRIDE] else [])
    offs = {}
    for i in sample:
        key = (np.round(q_ref[i], 4).tobytes(), np.round(gain[i], 3).tobytes())
        if key not in _CACHE:
            off = np.zeros(29)
            for _ in range(ITERS):
                e, z = hold_error(sim, q_ref[i], gain[i], off, bg)
                off = off + e * MASK
            _CACHE[key] = off
        offs[i] = _CACHE[key]
    O = np.zeros_like(q_ref)
    ks = sorted(offs)
    A = np.array([offs[k] for k in ks])
    for j in range(29):
        O[rows, j] = np.interp(rows, ks, A[:, j])
    return O, {k: np.round(offs[k][[0, 3, 14]], 3).tolist() for k in ks[::3]}
