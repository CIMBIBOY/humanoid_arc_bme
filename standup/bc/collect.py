"""Collect (observation frame, expert label) data with DART noise; success-filtered.
python collect.py --run-id 1 --n 2000 --out data/iter0.npz [--model student.npz] [--sigma-max 0.05]
Training conditions: default_rng([run_id, k]) (never the evaluation seeds 7 / 11, which are plain integer seeds).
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
    run_id, k, sigma_max, p0 = a
    rng = np.random.default_rng([run_id, k, 99])
    sigma = 0.0 if rng.uniform() < p0 else float(rng.uniform(0.01, sigma_max))
    cond, yaw = R.train_condition(run_id, k)
    r = R.run_episode(cond, yaw, _G["traj"], _G["model"], sigma=sigma, noise_seed=int(rng.integers(1 << 30)), record=True, honor_abort=False)
    r["sigma"] = sigma
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", type=int, required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--model")
    ap.add_argument("--sigma-max", type=float, default=0.05)
    ap.add_argument("--p-clean", type=float, default=0.2, help="share of episodes without noise")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.model,)) as p:
        res = p.map(_work, [(a.run_id, k, a.sigma_max, a.p_clean) for k in range(a.n)], chunksize=2)
    keep = [r for r in res if r["ok"]]
    meta = [{k: v for k, v in r.items() if k != "rec"} for r in res]
    print(json.dumps({"episodes": a.n, "success": len(keep), "rate": len(keep) / a.n,
                      "student": bool(a.model), "wall_s": round(time.time() - t0),
                      "ok_by_sigma": {s: [int(sum(r["ok"] for r in res if lo <= r["sigma"] < hi)), int(sum(1 for r in res if lo <= r["sigma"] < hi))]
                                      for s, (lo, hi) in {"0": (0, 1e-9), "0.01-0.02": (1e-9, 0.02), "0.02-0.035": (0.02, 0.035), "0.035+": (0.035, 1)}.items()}}), flush=True)
    d = {k: np.concatenate([r["rec"][k] for r in keep]) for k in ("frame", "phase", "label_t", "label_g")}
    lens = np.array([len(r["rec"]["frame"]) for r in keep])
    d["ep_len"] = lens
    d["ep_sigma"] = np.array([r["sigma"] for r in keep], np.float32)
    d["ep_ok_all"] = np.array([r["ok"] for r in res])
    d["ep_sigma_all"] = np.array([r["sigma"] for r in res], np.float32)
    np.savez(a.out, **d)
    print("saved", a.out, {k: v.shape for k, v in d.items()})


if __name__ == "__main__":
    main()
