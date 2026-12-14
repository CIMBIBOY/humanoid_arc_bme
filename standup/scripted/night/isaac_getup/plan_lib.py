"""Plan builders for the Isaac-in-the-loop optimisation (python of venvs/standup: numpy; planedit from night/hands)."""
import sys, json
from pathlib import Path
SC = Path("/home/satiadmin/isaacsim/wt_night_front/standup/scripted")
sys.path.insert(0, str(SC)); sys.path.insert(0, str(SC / "night/hands"))
import numpy as np
import planedit as PE
import player_core as PC

SIT_JSON = SC / "night/hands/tools/sit_final.json"

def v1_like(x15, waist_lean=0.0, lean_win=(2.2, 3.0, 7.5, 9.3), ankle=0.2, tau=75.0, pace=True, retry=9.4):
    """candA9 -> build_sit(x15 = 11 sit params + 4 hover params) -> ankle pre -> roll fade -> pace -> retry (= how v1 was built) plus an optional waist-pitch lean."""
    x = np.asarray(x15, float)
    tr = PE.build_sit(x[:11], tuple(x[11:15]))
    if waist_lean:
        t = PE.tvec(tr)
        w = PE.smooth(t, lean_win[0], lean_win[1]) * (1 - PE.smooth(t, lean_win[2], lean_win[3]))
        q = tr["q_ref"].copy(); q[:, 14] += waist_lean * w; tr["q_ref"] = q
    if ankle:
        tr = PE.with_ankle_pre(tr, ankle)
    tr["roll_fade_k0"], tr["roll_fade_k1"] = np.float64(1.0), np.float64(1.8)
    if pace:
        tr = PE.with_pace(tr, 9.3, 16.4, k=15.0, dead=0.06, stall_s=1.0, back_t=9.0, hold_s=1.0, tau_max=tau)
    if retry:
        tr = PE.with_retry(tr, retry)
    q = np.clip(np.asarray(tr["q_ref"], float), PC.JOINT_RANGE[:, 0] + 0.02, PC.JOINT_RANGE[:, 1] - 0.02)
    tr["q_ref"] = q
    return tr

def save(tr, path):
    PE.save(tr, str(path))
    z = PC.load_traj(str(path))
    return PC.validate(z, need_envelope=True)

def sit_x0():
    return np.array(json.load(open(SIT_JSON))["x"])


# ---------------------------------------------------------------- knot edits on top of a base plan (arms / waist), as night/hands/cma_h4.py
KN_L = (1.7, 1.9, 2.2, 2.5, 2.8, 3.3, 4.0, 5.0, 6.2)     # zero at the first and last knot
NJ_L = 5                                                   # d shoulder pitch, d shoulder roll, d elbow, d wrist pitch, d waist pitch
JR_L = {0: (15, 22, 1.0), 1: (16, 23, -1.0), 2: (18, 25, 1.0), 3: (20, 27, 1.0), 4: (14, 14, 0.0)}
LO_L = np.tile(np.array([-1.5, -0.7, -1.0, -1.0, -0.5]), len(KN_L) - 2)
HI_L = np.tile(np.array([1.8, 1.0, 1.5, 1.0, 0.4]), len(KN_L) - 2)

def knot_edit(base, x, KN=KN_L, JR=JR_L, nj=NJ_L):
    X = np.asarray(x, float).reshape(len(KN) - 2, nj)
    t = PE.tvec(base)
    q = np.asarray(base["q_ref"], float).copy()
    for k, (jl, jr, sg) in JR.items():
        d = np.interp(t, np.array(KN), np.r_[0, X[:, k], 0])
        q[:, jl] += d
        if jr != jl:
            q[:, jr] += sg * d
    q = np.clip(q, PC.JOINT_RANGE[:, 0] + 0.02, PC.JOINT_RANGE[:, 1] - 0.02)
    out = dict(base)
    out["q_ref"] = q
    return out

def load_plan(path):
    return PC.load_traj(str(path))
