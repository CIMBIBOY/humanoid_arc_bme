"""Rise test: robot placed in a squat on its feet, keyframes up to SONIC's default pose, then the Balancer holds.

python sim_rise.py --trials 20 [--bal-from 0.6] [--frames out.png]
"""
import argparse
import json

import mujoco
import numpy as np

from gsim import Sim, place_on_feet, DEFAULT, Camera, render_sheet, stance_calib
from balance import Balancer
from opt_stage import sample_cond
from traj import sym_pose, gain_profile, target_at
from sim_balance import calib

PATH = [[-2.159, 0.2, 2.6, -0.8, 0.0, -1.2, 0.25, 1.0, 0.0], [-2.107, 0.175, 2.359, -0.745, 0.0, -1.025, 0.244, 0.95, 0.0], [-2.012, 0.15, 2.117, -0.691, 0.0, -0.85, 0.237, 0.9, 0.0], [-1.854, 0.125, 1.876, -0.636, 0.0, -0.675, 0.231, 0.85, 0.0], [-1.626, 0.1, 1.635, -0.582, 0.0, -0.5, 0.225, 0.8, 0.0], [-1.342, 0.075, 1.393, -0.527, 0.0, -0.325, 0.219, 0.75, 0.0], [-1.02, 0.05, 1.152, -0.472, 0.0, -0.15, 0.213, 0.7, 0.0], [-0.676, 0.025, 0.91, -0.418, 0.0, 0.025, 0.206, 0.65, 0.0], [-0.318, 0.0, 0.669, -0.363, 0.0, 0.2, 0.2, 0.6, 0.0]]
SQUAT = PATH[0]
T_RISE = 4.0
RISE_KEYS = [(T_RISE * k / 4, PATH[2 * k]) for k in range(1, 4)] + [(T_RISE, None)]  # None = DEFAULT
WAIST_GAIN = 4.0
BAL = dict(kx=20.0, kv=3.0, ky=8.0, kvy=1.2)


def rise_keys(t0, g):
    return [(t0 + t, sym_pose(v) if v is not None else DEFAULT.copy(), g) for t, v in RISE_KEYS]


def run(cond, rng, bal_from, seconds_hold, frames=None):
    sim = Sim(cond["rand"])
    m, d = sim.m, sim.d
    place_on_feet(m, d, sim.qadr, sym_pose(SQUAT))
    d.qpos[2] += 0.005
    mujoco.mj_forward(m, d)
    g = gain_profile(leg=2.0, arm=3.0, waist=WAIST_GAIN)
    q_start = sim.q()
    for _ in range(25):  # settle 0.5 s
        sim.step(q_start, gain=g, dgain=np.sqrt(g))
    com_b, e0 = calib()
    keys = rise_keys(0.0, g)
    bal = Balancer(com_pelvis=com_b, e_ref=e0, **BAL)
    T = keys[-1][0] + seconds_hold
    cam = Camera(m) if frames else None
    shots, log = [], []
    n = int(T / 0.02)
    for i in range(n):
        t = i * 0.02
        tgt, gg = target_at(keys, t, q_start)
        if t >= bal_from * keys[-1][0]:
            cb, er = stance_calib(sim, tgt)
            off, e = bal(sim.q(), d.qpos[3:7].copy(), cb, er)
            tgt = tgt + off
        sim.step(tgt, gain=gg, dgain=np.sqrt(gg))
        log.append((sim.pelvis_z(), sim.tilt_deg(), float(np.abs(sim.dq()).max())))
        if cam and i % 25 == 0:
            shots.append((cam.shot(sim), f"t={t:.1f} z={sim.pelvis_z():.2f}"))
        if sim.pelvis_z() < 0.3 and t > 1:
            return {"ok": False, "t_fall": round(t, 2)}, shots
    L = np.array(log[-150:])
    ok = bool((L[:, 0] >= 0.73).all() and (L[:, 1] < 10).all() and L[-25:, 2].max() < 0.5)
    return {"ok": ok, "zmin3s": round(float(L[:, 0].min()), 3), "tiltmax3s": round(float(L[:, 1].max()), 1)}, shots


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--bal-from", type=float, default=0.6)
    ap.add_argument("--hold", type=float, default=5.0)
    ap.add_argument("--frames")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    res = []
    for k in range(a.trials):
        c = sample_cond(rng, nominal=(k == 0))
        r, shots = run(c, rng, a.bal_from, a.hold, frames=a.frames if k == 0 else None)
        if shots:
            render_sheet(shots, a.frames)
        res.append(r)
    print(json.dumps({"ok": sum(r["ok"] for r in res), "n": len(res), "res": res[:6]}))
