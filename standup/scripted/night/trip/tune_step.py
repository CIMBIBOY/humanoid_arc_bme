"""Random-search / (1+lambda)-ES tuning of the scripted stepping (ctl.WalkProgram) so that, without any obstacle, the swing foot
really lifts (>= ~5 cm) and travels forward, and the robot keeps standing. Output: step_params.json (used by loop.py)."""
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import loop as L  # noqa: E402
import ctl as C  # noqa: E402
import hf_lib as H  # noqa: E402
import argparse

SPACE = {  # name: (lo, hi)
    "dy": (0.02, 0.13), "Tsh": (0.4, 1.0), "Tsw": (0.4, 0.9), "Tdb": (0.3, 0.7), "clear": (0.06, 0.20),
    "k_abd": (0.0, 1.5), "k_fx": (0.4, 1.0), "ky": (3.0, 14.0), "kvy": (0.2, 2.0),
}
FIXED = {"stride": 0.10, "arc": True, "n_steps": 1}
_CACHE = {}


def get_snaps(seed, n):
    key = (seed, n)
    if key in _CACHE:
        return _CACHE[key]
    a = L.get_args(["--reflex", "none", "--floor", "off"])
    plans = {"back": L.load_plan(a.back), "front": None}
    out = []
    for ci, (c, y) in enumerate(H.conditions(seed, n, cal=True)):
        ep = L.Episode(c, y, 5000 + ci, plans, a)
        ev = {}
        if ep.recover(ev):
            out.append((ep, copy.deepcopy(ep.sim.d), copy.deepcopy(ep.stand), list(ep.sim.cmd_queue)))
    _CACHE[key] = out
    return out


def run_prog(ep, snap, side, params, plan, iks):
    d0, st0, cq = snap
    sim = ep.sim
    mujoco.mj_copyData(sim.d, sim.m, d0)
    st = copy.deepcopy(st0)
    sim.cmd_queue = list(cq)
    sim.effects = []
    ep.world.new_acc()
    kw = dict(params)
    kw.update(FIXED)
    prog = C.WalkProgram(plan["q_ref"][-1], side, iks=iks, **kw)
    t0 = float(sim.d.time) + 0.1
    st.begin_step(t0, prog)
    R = sim.R()
    fwd = R[:, 0].copy()
    fwd[2] = 0
    fwd /= np.linalg.norm(fwd)
    f0 = {k: sim.d.xpos[b].copy() for k, b in sim.b_foot.items()}
    lift = {"left": 0.0, "right": 0.0}
    fx = {"left": 0.0, "right": 0.0}
    tend = t0 + prog.T_total + 2.5
    while float(sim.d.time) < tend:
        t = float(sim.d.time)
        q, dq, quat, gyro = ep.meas()
        cmd = st.step_cmd(t, q, dq, quat, gyro)
        ep.world.tick(cmd["q"], cmd["kp"], cmd["kd"])
        for k, b in sim.b_foot.items():
            p = sim.d.xpos[b]
            lift[k] = max(lift[k], float(p[2] - f0[k][2]))
            fx[k] = max(fx[k], float((p - f0[k]) @ fwd))
        if sim.pelvis_z() < 0.45:
            break
    ok = bool(sim.pelvis_z() >= 0.70 and sim.tilt_deg() < 15)
    return ok, lift, fx


def evaluate(params, seed=7, n=10):
    snaps = get_snaps(seed, n)
    if not snaps:
        return -1.0, {}
    plan = snaps[0][2].plan
    iks = [C.LegIK(plan["q_ref"][-1], 0), C.LegIK(plan["q_ref"][-1], 1)]
    sc = []
    info = {"ok": 0, "n": 0, "lift": [], "fx": []}
    for ep, d0, st0, cq in snaps:
        for side in (0, 1):
            ok, lift, fx = run_prog(ep, (d0, st0, cq), side, params, plan, iks)
            sw = "right" if side else "left"
            ot = "left" if side else "right"
            lmin, fmin = lift[sw], fx[sw]          # n_steps = 1: only the swing foot moves
            s = float(ok) * min(lmin / 0.05, 1.0) * min(fmin / 0.06, 1.0)
            sc.append(s)
            info["ok"] += int(ok)
            info["n"] += 1
            info["lift"].append(round(lmin, 3))
            info["fx"].append(round(fmin, 3))
    return float(np.mean(sc)), info


def _eval_task(args):
    params, seed, n = args
    return evaluate(params, seed, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", default=str(HERE / "step_params.json"))
    ap.add_argument("--init", default="")
    a = ap.parse_args()
    rng = np.random.default_rng(1)
    names = list(SPACE)
    lo = np.array([SPACE[k][0] for k in names])
    hi = np.array([SPACE[k][1] for k in names])
    best = {"dy": 0.085, "Tsh": 0.5, "Tsw": 0.55, "Tdb": 0.35, "clear": 0.09, "k_abd": 1.0, "k_fx": 0.0, "ky": 5.0, "kvy": 1.0}
    if a.init:
        best.update(json.load(open(a.init))['params'])
    x = np.array([best[k] for k in names])
    from multiprocessing import Pool
    with Pool(a.procs) as pool:
        fb, ib = pool.apply(_eval_task, ((dict(zip(names, x)), a.seed, a.n),))
        print("start", round(fb, 3), ib["ok"], "/", ib["n"], flush=True)
        sigma = 0.25
        for it in range(a.iters):
            cand = [np.clip(x + sigma * (hi - lo) * rng.normal(size=len(x)) * (rng.uniform(size=len(x)) < 0.5), lo, hi) for _ in range(a.pop)]
            res = pool.map(_eval_task, [(dict(zip(names, c)), a.seed, a.n) for c in cand], chunksize=1)
            k = int(np.argmax([r[0] for r in res]))
            if res[k][0] > fb:
                fb, ib, x = res[k][0], res[k][1], cand[k]
            else:
                sigma *= 0.85
            print("it", it, "best", round(fb, 3), "ok", ib["ok"], "/", ib["n"], "lift med", np.median(ib["lift"]), "fx med", np.median(ib["fx"]),
                  {k_: round(v, 3) for k_, v in zip(names, x)}, flush=True)
            Path(a.out).write_text(json.dumps({"params": dict(zip(names, map(float, x))), "score": fb, "info": ib}, indent=1))


if __name__ == "__main__":
    main()
