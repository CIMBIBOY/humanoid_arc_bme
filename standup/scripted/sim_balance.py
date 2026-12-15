"""Standing-balance test: robot placed on its feet at SONIC's default pose (perturbed), then either a plain PD hold or
the Balancer. Also prints the calibration constants (COM in the pelvis frame, reference error).

python sim_balance.py --calib
python sim_balance.py --trials 50 --mode pd|bal [--leg-gain 2] [--tilt-deg 3] [--seconds 10]
"""
import argparse
import json
import math

import mujoco
import numpy as np

from gsim import Sim, place_on_feet, DEFAULT, EFF
from balance import Balancer
from opt_stage import sample_cond
from traj import gain_profile


def calib():
    sim = Sim()
    m, d = sim.m, sim.d
    place_on_feet(m, d, sim.qadr, DEFAULT)
    mujoco.mj_forward(m, d)
    R = d.xmat[1].reshape(3, 3)
    com_b = R.T @ (d.subtree_com[1] - d.xpos[1])
    b = Balancer(com_pelvis=com_b, e_ref=np.zeros(2))
    e = b.error(d.qpos[sim.qadr], d.qpos[3:7])
    # MuJoCo check of the FK-based error: COM minus mean of the sole points (world)
    return com_b, e


def run_trial(cond, mode, leg_gain, tilt_deg, seconds, com_b, e_ref, rng, kx=6.0, kv=1.2, ky=3.0, kvy=0.6, hip_k=0.0, ki=0.0, ankle_gain=None):
    sim = Sim(cond["rand"])
    m, d = sim.m, sim.d
    q0 = DEFAULT + rng.uniform(-0.05, 0.05, 29)
    root = place_on_feet(m, d, sim.qadr, q0)
    # tilt the whole robot about the feet by a random direction
    ax = rng.normal(size=2)
    ax = np.r_[ax / np.linalg.norm(ax), 0]
    ang = math.radians(tilt_deg)
    qr = np.zeros(4)
    mujoco.mju_axisAngle2Quat(qr, ax, ang)
    qn = np.zeros(4)
    mujoco.mju_mulQuat(qn, qr, d.qpos[3:7].copy())
    Rm = np.zeros(9)
    mujoco.mju_quat2Mat(Rm, qr)
    d.qpos[0:3] = Rm.reshape(3, 3) @ d.qpos[0:3]
    d.qpos[3:7] = qn
    d.qpos[2] += 0.003
    mujoco.mj_forward(m, d)
    g = gain_profile(leg=leg_gain, arm=1.0)
    if ankle_gain:
        g[[4, 5, 10, 11]] = ankle_gain
    bal = Balancer(kx=kx, kv=kv, ky=ky, kvy=kvy, com_pelvis=com_b, e_ref=e_ref, hip_k=hip_k, ki=ki)
    zmin, tiltmax = 9, 0
    n = int(seconds / 0.02)
    for i in range(n):
        tgt = DEFAULT.copy()
        if mode == "bal":
            off, e = bal(sim.q(), d.qpos[3:7].copy())
            tgt = tgt + off
        sim.step(tgt, gain=g, dgain=np.sqrt(g))
        zmin = min(zmin, sim.pelvis_z())
        tiltmax = max(tiltmax, sim.tilt_deg())
        if sim.pelvis_z() < 0.5:
            return {"ok": False, "t_fall": round(i * 0.02, 2)}
    ok = zmin > 0.70 and sim.tilt_deg() < 10 and float(np.abs(sim.dq()).max()) < 0.5
    return {"ok": bool(ok), "zmin": round(zmin, 3), "tiltmax": round(tiltmax, 1), "final_tilt": round(sim.tilt_deg(), 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--mode", default="bal")
    ap.add_argument("--leg-gain", type=float, default=2.0)
    ap.add_argument("--tilt-deg", type=float, default=3.0)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--kx", type=float, default=6.0)
    ap.add_argument("--kv", type=float, default=1.2)
    ap.add_argument("--ky", type=float, default=3.0)
    ap.add_argument("--kvy", type=float, default=0.6)
    ap.add_argument("--hip-k", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ki", type=float, default=0.0)
    ap.add_argument("--ankle-gain", type=float, default=None)
    a = ap.parse_args()
    com_b, e0 = calib()
    if a.calib:
        print("COM_PELVIS", np.round(com_b, 4).tolist(), "E_REF", np.round(e0, 4).tolist())
    else:
        rng = np.random.default_rng(a.seed)
        res = []
        for k in range(a.trials):
            c = sample_cond(rng)
            r = run_trial(c, a.mode, a.leg_gain, a.tilt_deg, a.seconds, com_b, e0, rng, a.kx, a.kv, a.ky, a.kvy, a.hip_k, a.ki, a.ankle_gain)
            res.append(r)
        print(json.dumps({"mode": a.mode, "leg_gain": a.leg_gain, "tilt": a.tilt_deg, "kx": a.kx, "kv": a.kv, "ky": a.ky, "ki": a.ki, "ag": a.ankle_gain,
                          "ok": sum(r["ok"] for r in res), "n": len(res),
                          "falls": [r.get("t_fall") for r in res if "t_fall" in r][:8]}))
