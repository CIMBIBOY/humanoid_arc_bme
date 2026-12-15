"""Batch clearance probe for the i2s arm edit (one Isaac instance): hand-hip / hand-hand distance of (plan | log counterfactual) under a delta on the arm joints.
Usage: py.sh bk_probe.py grid.json out.json     (grid = list of {name, amp:{joint_index: delta_left_convention}, rows:[...], src: plan|log})
Left-convention deltas: right arm gets the mirrored value (roll, yaw sign flipped; pitch/elbow/wrist-pitch same)."""
import sys, json, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "standup/scripted/night/reftest"))
grid_f, out_f = sys.argv[1], sys.argv[2]
sys.argv = ["reftest.py", "--synth", "none"]
import reftest as R
import numpy as np
np = R.np
MIRROR = {0: 1, 1: -1, 2: -1, 3: 1, 4: -1, 5: 1, 6: -1}   # shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw


def delta_vec(amp):
    d = np.zeros(29)
    for k, v in amp.items():
        k = int(k)
        d[15 + k] += v
        d[22 + k] += v * MIRROR[k]
    return d


def main():
    c = R.build_ctx(); R.prepare(c)
    plan = np.load(R.STANDUP / "scripted/traj/getup_back_i2.npz", allow_pickle=True)["q_ref"].astype(float)
    L = np.load(R.STANDUP / "robot_logs/2026-12-14/getup_run_20261214_195728.npz", allow_pickle=True)
    pol = np.where(L["phase"] == 2)[0]
    qlog = L["q"][pol].astype(float)                       # measured joints, row r = policy tick r
    grid = json.load(open(grid_f))
    out = []
    for g in grid:
        d = delta_vec(g["amp"])
        base = plan if g["src"] == "plan" else qlog
        res = {"hip": [], "hand": [], "arm": [], "torso": []}
        for r in g["rows"]:
            w = g.get("w", {}).get(str(r), 1.0) if isinstance(g.get("w"), dict) else (g["w"][g["rows"].index(r)] if "w" in g else 1.0)
            q = base[r] + w * d
            tf, _ = R.set_pose(c, q, c.hand_default["left"], c.hand_default["right"], [0, 0, 0.8], [1.0, 0, 0, 0])
            o = R.eval_tick(c, tf)
            for k in res:
                res[k].append(min(o[f"{k}_left"][0], o[f"{k}_right"][0]) * 1000)
        e = {"name": g["name"], "src": g["src"], "rows": g["rows"], **{k: v for k, v in res.items()}}
        out.append(e)
        print(g["name"], g["src"], {k: round(min(v), 1) for k, v in res.items()}, flush=True)
    json.dump(out, open(out_f, "w"))
    return 0


if __name__ == "__main__":
    rc = 2
    try:
        rc = main()
    finally:
        sys.stdout.flush()
    os._exit(rc)
