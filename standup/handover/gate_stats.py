#!/usr/bin/env python3
"""MuJoCo: the end state of the scripted get-up (v9) as the hand-over gate sees it.

Runs the deployed player (scripted/player_core.py) on scripted/gsim.py under the randomisation of scripted/evaluate.py (the same
condition stream as `evaluate.py --seed S`), and for every episode saves the measurable signals (q, dq, IMU quaternion, gyro) of
the last `--tail` seconds of the plan and of the hold after it, plus the true pelvis height. The gate is NOT applied here: apply
it offline with any definition (`gate_analyse.py`), so that the tolerances are chosen from data and not from the code that uses them.

    python gate_stats.py --seeds 7,11 --n 100 --workers 4 --out ../../../scratch/gate_stats.npz
"""
import argparse
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = Path(__file__).resolve().parent
STANDUP = HERE.parent
sys.path.insert(0, str(STANDUP / "scripted"))
sys.path.insert(0, str(STANDUP / "policy"))
from gsim import Sim  # noqa: E402
from opt_stage import sample_cond  # noqa: E402
from player_core import Player, load_traj  # noqa: E402

TRAJ = STANDUP / "scripted" / "traj" / "getup_v9.npz"
HOLD_S = 5.0


def conditions(seed, n):
    """(cond, yaw) of `evaluate.py --seed seed --trials n` (same rng consumption as bc/rollout.py:eval_conditions)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        c = sample_cond(rng)
        out.append((c, float(rng.uniform(-math.pi, math.pi))))
    return out


def episode(args):
    seed, k, cond, yaw = args
    traj = load_traj(str(TRAJ))
    sim = Sim(cond["rand"])
    rng = np.random.default_rng(cond["seed"])
    sim.reset_lying(rng, joint_noise=cond["noise"], yaw=yaw)
    pl = Player(traj)
    pl.start(sim.q(), 0.0)
    T = traj["t_end"] * (1 + int(traj.get("retry_max", 0))) + HOLD_S
    n = int(round(T / 0.02))
    rec = {k_: [] for k_ in ("t", "q", "dq", "quat", "gyro", "z")}
    t_done = None
    aborted = None
    for i in range(n):
        t = i * 0.02
        q, dq = sim.q(), sim.dq()
        quat = sim.d.qpos[3:7].copy()
        cmd = pl.step(t, q, dq, quat, sim.gyro())
        if cmd["abort"]:
            aborted = cmd["abort"]
            break
        if cmd["done"] and t_done is None:
            t_done = t
        if t_done is not None:
            for k_, v in (("t", t), ("q", q), ("dq", dq), ("quat", quat), ("gyro", sim.gyro()), ("z", sim.pelvis_z())):
                rec[k_].append(v)
        sim.step(cmd["q"], gain=cmd["kp"] / sim_kp0(), dgain=cmd["kd"] / sim_kd0())
        if t_done is not None and t >= t_done + HOLD_S - 1e-9:
            break
    out = {k_: np.asarray(v) for k_, v in rec.items()}
    out["meta"] = np.array([seed, k, int(aborted is not None), pl.retries, -1.0 if t_done is None else t_done])
    return out


def sim_kp0():
    from gsim import KP0
    return KP0


def sim_kd0():
    from gsim import KD0
    return KD0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="7,11")
    ap.add_argument("--n", type=int, default=100, help="trials per seed")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = []
    for s in (int(x) for x in a.seeds.split(",")):
        for k, (c, yaw) in enumerate(conditions(s, a.n)):
            jobs.append((s, k, c, yaw))
    t0 = time.time()
    with Pool(a.workers) as p:
        res = []
        for r in p.imap(episode, jobs, chunksize=1):
            res.append(r)
            print(f"{len(res)}/{len(jobs)} {time.time() - t0:.0f}s meta {r['meta'].tolist()}", flush=True)
    flat = {}
    for i, r in enumerate(res):
        for k_, v in r.items():
            flat[f"e{i:04d}_{k_}"] = v
    np.savez_compressed(a.out, n=len(res), **flat)


if __name__ == "__main__":
    main()
