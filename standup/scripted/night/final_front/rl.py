"""rl.py RUNDIR [seeds] : roll-test summary of an ig_sim result (r.json + s*_ticks.npz): trunk roll vs time, supine hold, limit table (phase 'roll')."""
import numpy as np, json, sys, glob
d = sys.argv[1]
r = json.load(open(d + "/r.json")) if glob.glob(d + "/r.json") else json.load(open(d + "/result.json"))
def Rm(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
J = "L_hip_p L_hip_r L_hip_y L_knee L_ank_p L_ank_r R_hip_p R_hip_r R_hip_y R_knee R_ank_p R_ank_r waist_y waist_r waist_p L_sh_p L_sh_r L_sh_y L_elb L_wr_r L_wr_p L_wr_y R_sh_p R_sh_r R_sh_y R_elb R_wr_r R_wr_p R_wr_y".split()
for t in r["trials"]:
    s = t["seed"]; z = np.load(f"{d}/s{s}_ticks.npz", allow_pickle=True); tt = z["t"]; tp = float(z["tp"])
    G = np.array([-Rm(q)[2] for q in z["quat"]]); roll = np.degrees(np.arctan2(G[:, 1], G[:, 0])); gx = G[:, 0]
    hold = tt - tp > 28.5
    print(f"== {d.split('/')[-1]} seed {s} cond {t['cond']} verdict {t['verdict']} fault {t['fault']}")
    print("roll(t-tp):", " ".join(f"{x:.0f}s:{roll[int(np.argmin(abs(tt-tp-x)))]:+.0f}" for x in range(0, 31, 2)))
    print(f"hold: min|roll| {np.abs(roll[hold]).min():.1f}  max gx {gx[hold].max():.2f} (supine<=-0.98)  roll min|.| over run {np.abs(roll).max():.0f}")
    l = (t.get("lim") or {}).get("roll"); c = (t.get("coll") or {}).get("roll") or {}
    if l:
        print("LIM roll: hand_rel", l["hand_speed_rel_torso"], "F_floor_dex", l["F_floor_dex"], "F_floor_wrist", l["F_floor_wrist"], "F_trunk", l["F_hand_trunk"], "F_self", l["F_self"], "tau", l["tau_ratio_peak"], "dq", l["dq_ratio_peak"])
    print("onsets roll", [o for o in (t.get("onsets") or []) if o[0] == "roll"], "hclr_min", c.get("hclr_min"), "clr_viol_s", c.get("clr_viol_s"), "hh_min", c.get("hh_min"))
    m = (z["pph"] == "roll")
    if m.any():
        tm = tt[m] - tp
        k = np.where(z["hclr"][m] < 0)[0]
        if len(k): print("hclr<0 at plan t:", f"{tm[k[0]]:.1f}..{tm[k[-1]]:.1f}", "n", len(k))
        ta = np.abs(z["tau_meas"][m]) / z["eff"][None]
        top = np.argsort(-ta.max(0))[:4]
        print("tau top:", " ".join(f"{J[j]}:{ta.max(0)[j]:.2f}@{tm[np.argmax(ta[:, j])]:.1f}s" for j in top))
        err = np.abs(z["q"] - z["qc"])[m]; top = np.argsort(-err.max(0))[:4]
        print("track err top:", " ".join(f"{J[j]}:{err.max(0)[j]:.2f}@{tm[np.argmax(err[:, j])]:.1f}s" for j in top))
