import json, sys
import numpy as np
sys.path.insert(0, "pydeps")
from evaluate import episode
from player_core import load_traj
from opt_stage import sample_cond
tr = load_traj(sys.argv[1]); mode = sys.argv[2]; N = int(sys.argv[3])
rng = np.random.default_rng(3); res = []
for k in range(N):
    c = sample_cond(rng)
    if mode == "noise":   # nominal physics, random start joints
        c = {"rand": {}, "seed": int(rng.integers(1e9)), "noise": 0.15}
    elif mode == "phys":  # random physics, no start noise
        c["noise"] = 0.0
    r, _ = episode(tr, c, 3.0, yaw=0.0, log_all=True)
    z = np.array(r["log"]["z"]); zs = max(z[i:i+50].min() for i in range(0, len(z)-50, 5))
    res.append((r["ok"], round(float(zs), 2)))
    if len(sys.argv) > 4: print(round(float(zs), 2), {k: (round(v, 2) if isinstance(v, float) else v) for k, v in c["rand"].items() if k in ("friction", "dmass", "delay_steps")}, "kp legs", np.round(np.mean(c["rand"].get("kp_scale", np.ones(29))[:12]), 2), "kp arms", np.round(np.mean(c["rand"].get("kp_scale", np.ones(29))[15:]), 2))
print(mode, sum(o for o, _ in res), "/", N, [z for _, z in res])
