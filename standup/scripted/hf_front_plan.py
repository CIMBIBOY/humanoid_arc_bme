"""Face-down plan builder: floor keys (prone -> ... -> hands-free squat, v9's Q_SQ pose) + v9 rows 724.. (squat hold, rise, stand).
Same construction as hf_plan.plan (which builds the back plan), with this plan's own phase names."""
import numpy as np
import hf_plan as HP
from make_traj import traj_dict

V9 = HP.V9
ROW_SQ = HP.ROW_SQ


def plan(keys, bal_floor_rows=None):
    """keys: [(t_end, q29, gain29, phase_name, bal_on), ...]; the last key must be HP.Q_SQ with gains HP.KP_SQ.
    Returns a trajectory dict (player_core format)."""
    tr = traj_dict(keys, HP.BAL, HP.Q_LIE0)
    N1 = tr["T"]
    out = dict(tr)
    mine = list(tr["phase_names"])
    names = mine + [n for n in HP.NAMES if n not in mine]
    ph = np.array([names.index(tr["phase_names"][p]) for p in tr["phase"]])
    ph9 = np.array([names.index(HP.NAMES[int(p)]) for p in V9["phase"][ROW_SQ:]])
    cat = lambda a, b: np.concatenate([a, b], 0)
    for k in ("q_ref", "kp", "kd", "bal", "com_b", "e_ref"):
        out[k] = cat(tr[k], V9[k][ROW_SQ:])
    out["phase"] = cat(ph, ph9)
    tl = np.full(N1, 180.0)
    tl[np.asarray(tr["bal"][:N1]) > 0] = 100.0
    out["tilt_lim"] = cat(tl, V9["tilt_lim"][ROW_SQ:])
    out["phase_names"] = names
    out["tilt_lim"] = np.where(out["bal"] > 0, np.minimum(out["tilt_lim"], 120.0), out["tilt_lim"])
    T = len(out["q_ref"])
    out["T"] = T
    out["t_end"] = T * 0.02
    for k in ("kx", "kv", "ky", "kvy", "max_shift", "hip_k"):
        out[k] = float(V9[k])
    out["retry_max"] = 0
    out["retry_row"] = -1
    if extras:
        # base plans with the opt-in Player features (pace / stall retry, hover, roll fade, k_roll, ready): copy every scalar key the base has and
        # shift each ROW index by the roll's length N1 (durations / gains are not shifted). A plan retry restarts at the back part (retry_restart_row).
        ROWKEYS = ("hover_row0", "hover_row1", "pace_row0", "pace_row1", "pace_back_row")
        for k in B:
            if k in out or np.asarray(B[k]).ndim != 0 or k in ("dt",):
                continue
            out[k] = B[k]
        for k in ROWKEYS:
            if k in B and int(B[k]) >= 0:
                out[k] = np.asarray(int(B[k]) + N1, dtype=np.asarray(B[k]).dtype)
        if int(B.get("retry_max", 0)) > 0:
            out["retry_restart_row"] = np.asarray(N1)
    out["N1"] = N1
    return out


save = HP.save


def plan_roll(keys, base="traj/getup_candA9.npz", t_back=0.0, hold_back=0.5, q_start=None, extras=False):
    """Fallback face-down plan: hands-free roll prone -> supine (keys: [(t_end, q29, gain29, phase_name, bal_on)]) followed by the
    complete hands-free back plan (default candA9: sit-up, ..., stand), joined by one key to the back plan's first row (supine lying pose)."""
    from player_core import load_traj
    from pathlib import Path
    B = load_traj(str(Path(__file__).resolve().parent / base))
    q_lie, g0 = B["q_ref"][0].copy(), B["kp"][0] / HP.KP0
    keys = list(keys)
    t_last = keys[-1][0]
    if t_back > 0:       # join to the back plan's first row (when the roll keys do not already end there)
        keys += [(t_last + t_back, q_lie, g0, "unroll", False), (t_last + t_back + hold_back, q_lie, g0, "unroll", False)]
    from gsim import PRONE_ANGLES
    tr = traj_dict(keys, HP.BAL, np.array(PRONE_ANGLES if q_start is None else q_start, float))      # rows start at the nominal prone pose
    N1 = tr["T"]
    out = dict(tr)
    mine = list(tr["phase_names"])
    bnames = [str(n) for n in B["phase_names"]]
    names = mine + [n for n in bnames if n not in mine]
    ph = np.array([names.index(tr["phase_names"][p]) for p in tr["phase"]])
    ph9 = np.array([names.index(bnames[int(p)]) for p in B["phase"]])
    cat = lambda a, b: np.concatenate([a, b], 0)
    for k in ("q_ref", "kp", "kd", "bal", "com_b", "e_ref"):
        out[k] = cat(tr[k], B[k])
    out["phase"] = cat(ph, ph9)
    out["tilt_lim"] = cat(np.full(N1, 180.0), B["tilt_lim"])
    if "hand_q" in B:          # opt-in finger posture of the base plan: the roll rows keep the default (open hand)
        out["hand_q"] = cat(np.zeros((N1, 14)), np.asarray(B["hand_q"], float))
    out["phase_names"] = names
    out["T"] = len(out["q_ref"])
    out["t_end"] = out["T"] * 0.02
    for k in ("kx", "kv", "ky", "kvy", "max_shift", "hip_k"):
        out[k] = float(B[k])
    for k in ("retry_max", "retry_row", "retry_phase", "retry_fwd_z", "retry_kp_scale"):
        if k in B:
            out[k] = B[k]
    if "retry_row" in out:
        out["retry_row"] = int(out["retry_row"]) + N1 if int(out["retry_row"]) >= 0 else -1
    if extras:
        # base plans with the opt-in Player features (pace / stall retry, hover, roll fade, k_roll, ready): copy every scalar key the base has and
        # shift each ROW index by the roll's length N1 (durations / gains are not shifted). A plan retry restarts at the back part (retry_restart_row).
        ROWKEYS = ("hover_row0", "hover_row1", "pace_row0", "pace_row1", "pace_back_row")
        for k in B:
            if k in out or np.asarray(B[k]).ndim != 0 or k in ("dt",):
                continue
            out[k] = B[k]
        for k in ROWKEYS:
            if k in B and int(B[k]) >= 0:
                out[k] = np.asarray(int(B[k]) + N1, dtype=np.asarray(B[k]).dtype)
        if int(B.get("retry_max", 0)) > 0:
            out["retry_restart_row"] = np.asarray(N1)
    out["N1"] = N1
    return out
