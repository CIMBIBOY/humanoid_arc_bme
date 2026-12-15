"""Tilt envelope for a trajectory: run it on N randomised MuJoCo conditions, take the per-row maximum IMU tilt over the
SUCCESSFUL runs, widen it (max filter +-WIN s) and add MARGIN deg, on the stance rows only (bal > 0: on the feet);
floor rows get 180 (no tilt abort while on the floor). Writes tilt_lim into the npz.

python envelope.py --traj traj/X.npz --trials 30 [--margin 15] [--out traj/X_env.npz]
"""
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, "pydeps")
from evaluate import episode
from opt_stage import sample_cond
from player_core import load_traj

ap = argparse.ArgumentParser()
ap.add_argument("--traj", required=True)
ap.add_argument("--trials", type=int, default=30)
ap.add_argument("--margin", type=float, default=15.0)
ap.add_argument("--win", type=float, default=0.5)
ap.add_argument("--seed", type=int, default=77)
ap.add_argument("--out")
a = ap.parse_args()
tr = load_traj(a.traj)
T = tr["T"]
rng = np.random.default_rng(a.seed)
tilts, n_ok = [], 0
for k in range(a.trials):
    c = sample_cond(rng, nominal=(k == 0))
    res, _ = episode(tr, c, 3.0, log_all=True)
    if res["ok"]:
        n_ok += 1
        # per PLAN row (retries restart the plan): the last attempt's tilt at each row
        tt = np.zeros(T)
        for row, tl in zip(res["log"]["row"], res["log"]["tilt"]):
            tt[row] = tl
        tilts.append(tt)
if not tilts:
    print(json.dumps({"error": "no successful run, no envelope"}))
    sys.exit(1)
M = np.max(np.array(tilts), 0)
w = int(a.win / 0.02)
Mw = np.array([M[max(0, i - w):i + w + 1].max() for i in range(T)])
lim = Mw + a.margin
lim[Mw > 60] = 180.0   # very tilted even in good runs: no tilt abort
lim[np.asarray(tr["bal"]) <= 0] = 180.0   # only stance rows (on the feet, balancer on) get a limit: on the floor a 'fall'
                                          # is a low-energy fall onto the floor and the retry/operator handles it
if int(tr.get("retry_max", 0)) > 0:   # before the retry check a seated/back failure must stay retryable: no abort
    from player_core import RETRY_WIN
    lim[:int(tr["retry_row"]) + RETRY_WIN + 1] = 180.0
lim = np.minimum(lim, 180.0)
z = dict(np.load(a.traj, allow_pickle=False))
z["tilt_lim"] = lim
np.savez(a.out or a.traj, **z)
print(json.dumps({"ok_runs": n_ok, "trials": a.trials, "rows_with_limit": int((lim < 180).sum()), "rows": T,
                  "min_lim": round(float(lim.min()), 1), "standing_lim_last": round(float(lim[-1]), 1)}))
