"""Feature extraction from recorded walks/falls for a trigger study (numpy only). python3 fg_feat.py --runs DIRS -> /tmp/fg_feat.npz"""
import argparse, sys
from pathlib import Path
import numpy as np
SCR = Path("/home/satiadmin/isaacsim/wt_night_front/standup/scripted")
sys.path.insert(0, str(SCR)); sys.path.insert(0, str(SCR / "night/fall"))
import fall_guard as FG
import json
ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--out", default="/tmp/fg_feat.npz"); a = ap.parse_args()
spec = json.load(open(SCR / "night/fall/final_spec_v3.json"))
pl = np.load(SCR / "traj/getup_v9.npz", allow_pickle=True)
cfg = dict(spec["cfg"], tilt_step=999.0, tilt_hard=999.0, tilt_soft=999.0, xi_margin=99.0, rate_fast=999.0)


def rot(qw):
    w, x, y, z = qw
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


out = {}
for d in a.runs.split(","):
    for f in sorted(Path(d).glob("*_fallstate_k*.npz")):
        z = np.load(f); rows, e0 = z["rows"], z["e0"]
        g = FG.FallGuard(cfg=cfg, poses=spec["poses"], com_b=np.asarray(pl["com_b"][-1]), e_nom=np.asarray(pl["e_ref"][-1]))
        g.reset(); g.arm()
        if not np.isnan(e0).any():
            g.e0 = np.asarray(e0, float).copy()
        F = []
        for i in range(len(rows)):
            r = rows[i]
            R = rot(r[6:10]); gyro = R.T @ r[13:16]
            g.step(r[0], r[19:48], r[48:77], r[6:10], gyro, None, r[77:106])
            ft = g.feat or {}
            sd = ft.get("sd", np.nan)
            F.append([r[0], ft.get("tilt", np.nan), sd, ft.get("sd_com", np.nan), ft.get("rate", np.nan), float(np.linalg.norm(gyro)), float(bool(g.stepping)), r[5], r[2],
                      float(np.linalg.norm(ft.get("ev", [np.nan, np.nan]))) if "ev" in ft else np.nan])
        out[f"{Path(d).name}_{f.name[-6:-4]}"] = np.array(F)
np.savez_compressed(a.out, **out)
print(len(out), "cycles ->", a.out, " columns: t tilt sd sd_com rate_al gyro_norm stepping pelvis_z fired ev_norm")
