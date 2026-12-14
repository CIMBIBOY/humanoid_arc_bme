"""Offline detector evaluation on recorded pipeline walks/falls (numpy only, no Isaac).
python3 fg_offline.py --runs DIR[,DIR..] --variants JSON
Feeds the recorded 50 Hz lowstate-equivalent stream (q, dq, pelvis quat, body-frame gyro, SONIC q command) of every cycle through FallGuard (armed from the
first row, e0 from the run) and reports for every variant: false alarms on the walking/standing rows before the trip (and on cycles without a fall), and for every fall
the time the guard fires relative to (a) the fire of the recorded run and (b) the pelvis dropping below 0.5 m (the 'last chance' time)."""
import argparse, json, sys
from pathlib import Path
import numpy as np
SCR = Path("/home/satiadmin/isaacsim/wt_night_front/standup/scripted")
sys.path.insert(0, str(SCR)); sys.path.insert(0, str(SCR / "night/fall"))
import fall_guard as FG

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--variants", default="")
ap.add_argument("--spec", default=str(SCR / "night/fall/final_spec_v3.json"))
a = ap.parse_args()
spec = json.load(open(a.spec))
pl = np.load(SCR / "traj/getup_v9.npz", allow_pickle=True)
variants = json.load(open(a.variants)) if a.variants else [{"name": "base"}]


def rot(qw):
    w, x, y, z = qw
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


events = []
for d in a.runs.split(","):
    for f in sorted(Path(d).glob("*_fallstate_k*.npz")):
        z = np.load(f)
        events.append((str(f), z["rows"], z["e0"]))
print(len(events), "recorded cycles")
for var in variants:
    cfg = dict(spec.get("cfg") or {}, **(var.get("cfg") or {}))
    fa, nfall, lead, lead_pel, nneg_rows, wf = 0, 0, [], [], 0, 0
    per = []
    for f, rows, e0 in events:
        g = FG.FallGuard(cfg=cfg, poses=spec["poses"], com_b=np.asarray(pl["com_b"][-1]), e_nom=np.asarray(pl["e_ref"][-1]))
        g.reset(); g.arm()
        if not np.isnan(e0).any():
            g.e0 = np.asarray(e0, float).copy()
        rec_fire = np.argmax(rows[:, 2] > 0) if (rows[:, 2] > 0).any() else None
        low = np.argmax(rows[:, 5] < 0.5) if (rows[:, 5] < 0.5).any() else None
        fired_i = None
        walk_fire = None          # fire during the normal-walking part of a fall cycle (more than 3 s before the pelvis goes below 0.5 m): a false alarm
        for i in range(len(rows)):
            r = rows[i]
            if np.isnan(r[77:106]).any():
                continue
            R = rot(r[6:10])
            gyro = R.T @ r[13:16]
            out = g.step(r[0], r[19:48], r[48:77], r[6:10], gyro, None, r[77:106])
            if out is not None and g.state not in ("armed", "disarmed"):
                if i < 50:            # start-up artefact of the offline run (guard not yet settled on the recorded stream): restart it
                    g.reset(); g.arm()
                    if not np.isnan(e0).any():
                        g.e0 = np.asarray(e0, float).copy()
                    continue
                if low is not None and rows[i, 0] < rows[low, 0] - 3.0:
                    walk_fire = i
                fired_i = i
                break
        # negatives: rows strictly before the recorded fall (pelvis < 0.5 m or recorded fire) -> a fire there is a false alarm unless the robot really falls later
        if rec_fire is None and low is None:
            nneg_rows += len(rows)
            if fired_i is not None:
                fa += 1
            per.append((Path(f).parent.name + Path(f).name[-8:-4], "NEG", fired_i))
            continue
        nfall += 1
        wf += walk_fire is not None
        end = low if low is not None else rec_fire
        if fired_i is None:
            per.append((Path(f).parent.name + Path(f).name[-8:-4], "FALL no-fire", None))
        elif fired_i > end:
            per.append((Path(f).parent.name + Path(f).name[-8:-4], "FALL late", round(float((rows[fired_i, 0] - rows[end, 0])), 2)))
            lead_pel.append(float(rows[end, 0] - rows[fired_i, 0]))
        else:
            lead.append(float(rows[rec_fire, 0] - rows[fired_i, 0]) if rec_fire is not None else 0.0)
            lead_pel.append(float(rows[end, 0] - rows[fired_i, 0]))
            per.append((Path(f).parent.name + Path(f).name[-8:-4], "FALL", round(lead_pel[-1], 2)))
    print(f"{var['name']}: no-fall cycles (recovered stumbles/pushes) where it fired {fa}; fall cycles whose NORMAL walking part false-fired {wf}; falls {nfall}; lead before the pelvis passes 0.5 m: "
          f"median {np.median(lead_pel) if lead_pel else float('nan'):.2f} s, min {min(lead_pel) if lead_pel else float('nan'):.2f}; no-fire/late {sum(1 for p in per if p[1] in ('FALL no-fire', 'FALL late'))}")
    if var.get("verbose"):
        for p in per:
            print("   ", p)
