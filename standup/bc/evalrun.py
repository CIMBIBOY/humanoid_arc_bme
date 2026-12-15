"""Evaluate the expert or a student on the evaluate.py conditions (seeds), in parallel.
python evalrun.py --seeds 7 11 --trials 100 [--model m.npz] [--workers 14] [--out res.json]
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import rollout as R
import common as C
from player_core import load_traj

_G = {}


def _init(model_path):
    _G["traj"] = load_traj(R.TRAJ)
    _G["model"] = C.NumpyMLP(model_path) if model_path else None


def _work(a):
    cond, yaw, sigma, nseed = a
    r = R.run_episode(cond, yaw, _G["traj"], _G["model"], sigma=sigma, noise_seed=nseed)
    return r


def evaluate(model_path, seeds, trials, workers=14, sigma=0.0):
    conds = []
    for s in seeds:
        conds += [(c, y, sigma, 1000 + k) for k, (c, y) in enumerate(R.eval_conditions(s, trials))]
    with Pool(workers, initializer=_init, initargs=(model_path,)) as p:
        res = p.map(_work, conds, chunksize=1)
    out = {}
    for j, s in enumerate(seeds):
        out[s] = res[j * trials:(j + 1) * trials]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 11])
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--sigma", type=float, default=0.0)
    ap.add_argument("--out")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    t0 = time.time()
    out = evaluate(a.model, a.seeds, a.trials, a.workers, a.sigma)
    summ = {}
    for s, rs in out.items():
        summ[s] = R.summarize(rs)
        print(a.label, "seed", s, json.dumps(summ[s]), flush=True)
    allr = [r for rs in out.values() for r in rs]
    summ["all"] = R.summarize(allr)
    print(a.label, "ALL", json.dumps(summ["all"]), f"wall {time.time() - t0:.0f}s", flush=True)
    if a.out:
        json.dump({"summary": {str(k): v for k, v in summ.items()}, "trials": {str(k): v for k, v in out.items()}}, open(a.out, "w"), default=float)


if __name__ == "__main__":
    main()
