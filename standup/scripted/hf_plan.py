"""Hands-free plan builder: floor keys (lying -> squat pose of v9 row 724) + v9 rows 724.. (hold, rise, stand)."""
import os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_traj import traj_dict
from gsim import KP0, KD0, J
from traj import sym_pose, gain_profile
from player_core import load_traj

V9 = load_traj(str(HERE / "traj/getup_v9.npz"))
ROW_SQ = 724
Q_SQ = V9["q_ref"][ROW_SQ].copy()
KP_SQ = V9["kp"][ROW_SQ] / KP0
Q_LIE0 = V9["q_ref"][0].copy()
NAMES = [str(s) for s in V9["phase_names"]]
BAL = dict(kx=10.0, kv=2.0, ky=5.0, kvy=1.0, max_shift=0.5)

def plan(keys, bal_from=None):
    """keys: [(t_end, q29, gain29, phase_name, bal_on), ...]; last key must be Q_SQ with gains KP_SQ."""
    tr = traj_dict(keys, BAL, Q_LIE0)
    N1 = tr["T"]
    out = dict(tr)
    names = NAMES
    # map phase indices to NAMES
    ph = np.array([names.index(tr["phase_names"][p]) for p in tr["phase"]])
    cat = lambda a, b: np.concatenate([a, b], 0)
    out["q_ref"] = cat(tr["q_ref"], V9["q_ref"][ROW_SQ:])
    out["kp"] = cat(tr["kp"], V9["kp"][ROW_SQ:])
    out["kd"] = cat(tr["kd"], V9["kd"][ROW_SQ:])
    out["bal"] = cat(tr["bal"], V9["bal"][ROW_SQ:])
    out["com_b"] = cat(tr["com_b"], V9["com_b"][ROW_SQ:])
    out["e_ref"] = cat(tr["e_ref"], V9["e_ref"][ROW_SQ:])
    out["phase"] = cat(ph, V9["phase"][ROW_SQ:])
    tl = np.full(N1, 180.0)
    tl[np.asarray(tr['bal'][:N1]) > 0] = 100.0   # stance rows of the floor part: a limit < 179 so validate(need_envelope) passes
    out["tilt_lim"] = cat(tl, V9["tilt_lim"][ROW_SQ:])
    out["phase_names"] = names
    out["tilt_lim"] = np.where(out["bal"] > 0, np.minimum(out["tilt_lim"], 120.0), out["tilt_lim"])
    T = len(out["q_ref"])
    out["T"] = T; out["t_end"] = T * 0.02
    for k in ("kx", "kv", "ky", "kvy", "max_shift", "hip_k"):
        out[k] = float(V9[k])
    out["retry_max"] = 0
    out["retry_row"] = -1
    out["N1"] = N1
    return out

def save(tr, path):
    keep = ["q_ref","kp","kd","bal","com_b","e_ref","phase","phase_names","tilt_lim","dt","kx","kv","ky","kvy","max_shift","hip_k",
            "retry_row","retry_max"]
    d = {k: (np.array(tr[k]) if k in ("phase_names",) else tr[k]) for k in keep}
    np.savez(path, **d)
