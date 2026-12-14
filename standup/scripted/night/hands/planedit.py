import os
os.environ.setdefault("GR00T_WBC_DIR", "/home/satiadmin/isaacsim/GR00T-WholeBodyControl")
"""Plan variants built from candA9's arrays (principled, parametrised edits; no per-seed tuning)."""
import numpy as np
from pathlib import Path
import sys
SC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SC))
from player_core import load_traj

BASE = str(SC / "traj" / "getup_candA9.npz")


def base():
    tr = load_traj(BASE)
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in tr.items()}


def row(t):
    return int(round(t / 0.02))


def with_hover(tr, t0=1.7, t1=2.6, eps_land=-0.12, blend=0.0, hip_min=None):
    tr = dict(tr)
    if hip_min is not None:
        tr["hover_hip_min"] = float(hip_min)
    tr["hover_row0"], tr["hover_row1"], tr["hover_eps_land"] = float(row(t0)), float(row(t1)), float(eps_land)
    if blend > 0:
        tr["hover_blend"] = float(row(blend))
    return tr


def save(tr, path):
    keep = ["q_ref", "kp", "kd", "bal", "com_b", "e_ref", "phase", "phase_names", "tilt_lim", "dt", "kx", "kv", "ky", "kvy", "max_shift", "hip_k",
            "retry_row", "retry_max", "retry_fwd_z", "k_roll", "k_roll_d", "hover_row0", "hover_row1", "hover_eps_land", "hover_blend", "hover_hip_min", "roll_fade_k0", "roll_fade_k1",
            "ready_gyro_rms", "ready_tilt_deg", "ready_s", "pace_row0", "pace_row1", "pace_k", "pace_dead", "pace_rho_min", "pace_max_delay", "pace_stall_s", "pace_back_row", "pace_hold_s", "pace_retry_max", "pace_tau_max", "hand_q"]
    d = {k: (np.array(tr[k]) if k == "phase_names" else tr[k]) for k in keep if k in tr}
    np.savez(path, **d)


def smooth(t, t0, t1):
    f = np.clip((t - t0) / max(t1 - t0, 1e-9), 0, 1)
    return 3 * f * f - 2 * f ** 3


def tvec(tr):
    return np.arange(tr["T"]) * tr["dt"]


def kp_window(tr, t0, t1, joints, scale, ramp=0.1, kd_scale=None):
    """scale the kp (and kd by kd_scale, default sqrt(scale)) of `joints` smoothly to `scale` inside [t0, t1]."""
    tr = dict(tr)
    t = tvec(tr)
    w = smooth(t, t0 - ramp, t0) * (1 - smooth(t, t1, t1 + ramp))
    kds = np.sqrt(scale) if kd_scale is None else kd_scale
    kp, kd = tr["kp"].copy(), tr["kd"].copy()
    for j in joints:
        kp[:, j] *= 1 + (scale - 1) * w
        kd[:, j] *= 1 + (kds - 1) * w
    tr["kp"], tr["kd"] = kp, kd
    return tr


def arm_bump(tr, t0, t1, t2, t3, d_sh, d_el=0.0):
    """shoulder pitch (both) += d_sh * bump (rises over [t0,t1], falls over [t2,t3]); elbow likewise d_el."""
    tr = dict(tr)
    t = tvec(tr)
    w = smooth(t, t0, t1) * (1 - smooth(t, t2, t3))
    q = tr["q_ref"].copy()
    q[:, 15] += d_sh * w; q[:, 22] += d_sh * w
    q[:, 18] += d_el * w; q[:, 25] += d_el * w
    tr["q_ref"] = q
    return tr


def _interp(tr, arr, tt):
    t = tvec(tr)
    return np.interp(tt, t, arr)


HOVER_HIP_MIN = -2.1


def build_sit(p, hover=None, tr0=None):
    """sit-up edit of candA9: p = [kick_t0, kick_dur, hipT, knee_pre, knee_t0, knee_dur, hip_late, arm_shift, (arm_peak, arm_end, hip_kp)];
    hover = None or (t0, t1, eps_land[, blend_s])."""
    p = list(p) + [0.0, 0.0, 1.0][len(p) - 8:] if len(p) < 11 else list(p)
    kick_t0, kick_dur, hipT, knee_pre, knee_t0, knee_dur, hip_late, arm_shift, arm_peak, arm_end, hip_kp = [float(x) for x in p]
    b = tr0 or base()
    tr = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in b.items()}
    t = tvec(tr)
    q = tr["q_ref"].copy()
    qb = b["q_ref"]
    # hips (both, symmetric): cosine kick, then the baseline's own later drift on top
    f = np.clip((t - kick_t0) / kick_dur, 0, 1)
    f = 0.5 - 0.5 * np.cos(np.pi * f)
    i19 = int(round(1.9 / 0.02))
    late = smooth(t, 1.9, 2.4) * hip_late
    drift = np.where(t > 1.9, qb[:, 0] - qb[i19, 0], 0.0)
    h_new = hipT * f + drift + late
    # keep the baseline where it is further along than the new kick (before the kick the baseline is 0 too)
    w = smooth(t, 1.2, 1.3) * (1 - smooth(t, 2.6, 3.0))     # edit window weight
    for j in (0, 6):
        q[:, j] = qb[:, j] * (1 - w) + h_new * w
    # knee pre-bend bump
    kb = knee_pre * smooth(t, knee_t0, knee_t0 + 0.2) * (1 - smooth(t, knee_t0 + knee_dur, knee_t0 + knee_dur + 0.4))
    for j in (3, 9):
        q[:, j] = qb[:, j] + kb
    # ankle keeps the soles parallel with the knee bump (baseline relation ankle ~ -0.? : hold hip+knee+ankle of the bump 0 for the knee only)
    for j in (4, 10):
        q[:, j] = qb[:, j] - 0.0 * kb
    # arm swing time shift (shoulders, elbows, rolls: joints 15..28)
    if abs(arm_shift) > 1e-6:
        wa = smooth(t, 0.9, 1.1) * (1 - smooth(t, 1.7, 2.0))
        for j in range(15, 29):
            q[:, j] = np.interp(t - arm_shift * wa, t, qb[:, j])
    # arm swing amplitude: deeper overhead (arm_peak, rad added to shoulder pitch around t 0.8-1.3), end of the slam (arm_end, t 1.3-2.8)
    top = smooth(t, 0.8, 1.0) * (1 - smooth(t, 1.15, 1.3))
    aft = smooth(t, 1.3, 1.5) * (1 - smooth(t, 2.2, 2.8))
    for j in (15, 22):
        q[:, j] += arm_peak * top + arm_end * aft
    tr["q_ref"] = q
    if abs(hip_kp - 1.0) > 1e-9:
        tr = kp_window(tr, 1.3, 1.9, [0, 6], hip_kp, ramp=0.05, kd_scale=1.0)
    if hover is not None:
        tr = with_hover(tr, *hover, hip_min=HOVER_HIP_MIN)
    return tr


def with_pace(tr, t0, t1, k=15.0, dead=0.06, rho_min=-0.5, max_delay=8.0, stall_s=0.0, back_t=None, hold_s=1.0, retry_max=2, tau_max=None):
    tr = dict(tr)
    if stall_s > 0:
        tr["pace_stall_s"], tr["pace_hold_s"], tr["pace_retry_max"] = float(stall_s), float(hold_s), float(retry_max)
        tr["pace_back_row"] = float(row(back_t if back_t is not None else t0))
        if tau_max is not None:
            tr["pace_tau_max"] = float(tau_max)
    tr["pace_row0"], tr["pace_row1"] = float(row(t0)), float(row(t1))
    tr["pace_k"], tr["pace_dead"], tr["pace_rho_min"], tr["pace_max_delay"] = float(k), float(dead), float(rho_min), float(max_delay)
    return tr


ARM_ANCH = (2.4, 5.5, 9.0, 13.0)


def arm_edit(tr, offs, anchors=ARM_ANCH, ramp0=2.0):
    """offs: [n_anchor, 3] = (d shoulder pitch, d shoulder roll (left +, right -), d elbow), added to both arms, interpolated in time."""
    offs = np.asarray(offs, float).reshape(len(anchors), 3)
    tr = dict(tr)
    t = tvec(tr)
    q = tr["q_ref"].copy()
    xs = np.r_[ramp0, anchors]
    for k, (jl, jr, sg) in enumerate(((15, 22, 1.0), (16, 23, None), (18, 25, 1.0))):
        ys = np.r_[0.0, offs[:, k]]
        d = np.interp(t, xs, ys)
        # smoothstep the first segment
        q[:, jl] += d
        q[:, jr] += d if k != 1 else -d
    tr["q_ref"] = q
    return tr


def with_retry(tr, t_row, retry_max=2, fwd_z=0.3):
    """whole-plan restart (Player's existing retry) if the pelvis x axis points up (z > fwd_z) inside the 1 s window after t_row:
    the robot slumped / fell back onto its back during the lift. Rows up to the end of the window get no tilt limit (validate allows it)."""
    tr = dict(tr)
    r0 = row(t_row)
    tr["retry_row"], tr["retry_max"], tr["retry_fwd_z"] = float(r0), float(retry_max), float(fwd_z)
    lim = np.asarray(tr["tilt_lim"], float).copy()
    lim[:r0 + 51] = 180.0
    tr["tilt_lim"] = lim
    return tr


def with_ankle_pre(tr, d, t0=6.5, t1=8.5, joints=(4, 10)):
    """ankle pitch offset ramped in during the tuck: shifts the seated pelvis forward over the feet before the lift"""
    tr = dict(tr); q = np.asarray(tr["q_ref"], float).copy(); w = smooth(tvec(tr), t0, t1)
    for j in joints:
        q[:, j] += d * w
    tr["q_ref"] = q
    return tr


ARM2 = (1.0, 1.7, 2.5, 3.5, 4.5, 5.6, 6.5, 8.0)


def arm_edit2(tr, offs, anchors=ARM2, ramp0=0.4):  # NB ramp0 < first anchor
    """like arm_edit with arbitrary anchors; offs has len(anchors)-1 rows, the last anchor is forced to 0 so the offset fades out before the lift"""
    offs = np.asarray(offs, float).reshape(len(anchors) - 1, 3)
    return arm_edit(tr, np.vstack([offs, np.zeros((1, 3))]), anchors=anchors, ramp0=ramp0)


# ---------- COM-preserving arm edits (round 2) ----------
_SIM = {}


def _sim():
    if "s" not in _SIM:
        from gsim import Sim
        _SIM["s"] = Sim()
    return _SIM["s"]


def com_err(q29):
    """balancer error e = (COM - support centre) [x, y] in the heading frame for the pose q29 on flat feet (kinematics only)."""
    from gsim import stance_calib
    return stance_calib(_sim(), np.asarray(q29, float))[1]


def com_shift(tr_ref, tr_new, rows):
    """e_new - e_ref for the given plan rows (n, 2): how far the arm edit moved the COM relative to the feet at the planned pose."""
    return np.array([com_err(tr_new["q_ref"][i]) - com_err(tr_ref["q_ref"][i]) for i in rows])


def com_compensate(tr_ref, tr_new, rows, smooth_rows=15, max_corr=0.15):
    """Keep the planned COM over the feet when the arms moved: per row, ankle pitch (both legs) is corrected by a 1-D Newton step so that e_x of the
    new pose equals e_x of the reference pose; the correction is smoothed over +-smooth_rows. Returns a plan with the corrected q_ref and the residual shift."""
    rows = np.asarray(rows, int)
    q = np.asarray(tr_new["q_ref"], float).copy()
    corr = np.zeros(len(q))
    h = 0.02
    full = rows
    rows = np.unique(np.r_[rows[::6], rows[-1]])       # solve every 6th row, interpolate in between
    for i in rows:
        e0 = com_err(tr_ref["q_ref"][i])[0]
        a = 0.0
        for _ in range(3):
            qq = q[i].copy(); qq[[4, 10]] += a
            e = com_err(qq)[0] - e0
            if abs(e) < 2e-4:
                break
            q2 = qq.copy(); q2[[4, 10]] += h
            g = (com_err(q2)[0] - com_err(qq)[0]) / h
            if abs(g) < 1e-3:
                break
            a -= e / g
            a = float(np.clip(a, -max_corr, max_corr))
        corr[i] = a
    corr[full] = np.interp(full, rows, corr[rows])
    rows = full
    k = np.ones(2 * smooth_rows + 1) / (2 * smooth_rows + 1)
    cs = np.convolve(np.pad(corr, smooth_rows, mode="edge"), k, mode="valid")
    cs[rows.min():rows.max() + 1] = cs[rows.min():rows.max() + 1]
    cs[:rows.min()] = 0.0
    q[:, 4] += cs; q[:, 10] += cs
    out = dict(tr_new); out["q_ref"] = q
    return out, cs


def arm_lift(tr, t_raise=1.8, dur=0.4, P=1.0, roll=0.5, elb=0.3, t_fade0=6.0, t_fade1=8.5, swing_cap=None):
    """Arms forward during sit-up landing / tuck: both shoulder pitches are at least P rad forward (q <= -P*w(t)) from t_raise on (w ramps 0->1 over dur),
    shoulder roll abducted by `roll` and the elbow bent by `elb` more, both faded out between t_fade0 and t_fade1 (the lift starts with the baseline arms).
    swing_cap: if given, the back-swing shoulder pitch of the plan is limited to >= -swing_cap (rad) so the hands stay off the floor behind the head."""
    tr = dict(tr)
    t = tvec(tr)
    q = np.asarray(tr["q_ref"], float).copy()
    w = smooth(t, t_raise, t_raise + dur)
    wf = 1.0 - smooth(t, t_fade0, t_fade1)
    for j in (15, 22):
        q[:, j] = np.minimum(q[:, j], -P * w * wf)
        if swing_cap is not None:
            q[:, j] = np.maximum(q[:, j], -swing_cap)
    for j in (16,):
        q[:, j] += roll * w * wf
    for j in (23,):
        q[:, j] -= roll * w * wf
    for j in (18, 25):
        q[:, j] += elb * w * wf
    tr["q_ref"] = q
    return tr


def arm_edit4(tr, offs, anchors, ramp0=0.2):
    """offs [len(anchors)-1, 4] = (d shoulder pitch, d shoulder roll (left +, right -: abduction), d elbow, d wrist pitch), both arms, interpolated; last anchor = 0."""
    offs = np.vstack([np.asarray(offs, float).reshape(len(anchors) - 1, 4), np.zeros((1, 4))])
    tr = dict(tr)
    t = tvec(tr)
    q = np.asarray(tr["q_ref"], float).copy()
    xs = np.r_[ramp0, anchors]
    for k, (jl, jr, sg) in enumerate(((15, 22, 1.0), (16, 23, -1.0), (18, 25, 1.0), (20, 27, 1.0))):
        d = np.interp(t, xs, np.r_[0.0, offs[:, k]])
        q[:, jl] += d
        q[:, jr] += sg * d
    tr["q_ref"] = q
    return tr


def arm_abduct_rise(tr, roll=0.4, t0=10.0, t1=10.6, t2=15.5, t3=17.4, pitch=0.0, elb=0.0):
    """shoulder roll abducted by `roll` (left +, right -) from t0..t1 (ramp in), held to t2, ramp out to t3: keeps the hands outside the hip/knee links in the squat and the rise.
    Optional shoulder-pitch (forward = negative) and elbow offsets with the same envelope."""
    tr = dict(tr)
    t = tvec(tr)
    q = np.asarray(tr["q_ref"], float).copy()
    w = smooth(t, t0, t1) * (1.0 - smooth(t, t2, t3))
    q[:, 16] += roll * w
    q[:, 23] -= roll * w
    if pitch:
        q[:, 15] += pitch * w; q[:, 22] += pitch * w
    if elb:
        q[:, 18] += elb * w; q[:, 25] += elb * w
    tr["q_ref"] = q
    return tr


def recalib(tr, rows=None):
    """Recompute com_b / e_ref (balancer reference: COM in the pelvis frame and the error at the planned pose) from the (edited) q_ref, as make_traj.write does,
    for every row where the balancer is on. Needed after any arm edit that overlaps balancer rows, otherwise the balancer sees the arm COM shift as an error."""
    from gsim import stance_calib
    tr = dict(tr)
    bal = np.asarray(tr["bal"])
    com_b = np.asarray(tr["com_b"], float).copy(); e_ref = np.asarray(tr["e_ref"], float).copy()
    rows = np.nonzero(bal > 0)[0] if rows is None else np.asarray(rows)
    for i in rows:
        com_b[i], e_ref[i] = stance_calib(_sim(), np.asarray(tr["q_ref"][i], float))
    tr["com_b"], tr["e_ref"] = com_b, e_ref
    return tr


def recalib_delta(tr_ref, tr_new, rows=None):
    """Like recalib, but keeps the plan's own calibration: com_b / e_ref of tr_new = those of tr_ref + (calib(q_new) - calib(q_ref)) on the balancer rows,
    so rows whose pose did not change keep their values exactly."""
    from gsim import stance_calib
    tr = dict(tr_new)
    bal = np.asarray(tr["bal"])
    com_b = np.asarray(tr_ref["com_b"], float).copy(); e_ref = np.asarray(tr_ref["e_ref"], float).copy()
    rows = np.nonzero(bal > 0)[0] if rows is None else np.asarray(rows)
    for i in rows:
        if np.array_equal(tr_new["q_ref"][i], tr_ref["q_ref"][i]):
            continue
        c1, e1 = stance_calib(_sim(), np.asarray(tr_new["q_ref"][i], float))
        c0, e0 = stance_calib(_sim(), np.asarray(tr_ref["q_ref"][i], float))
        com_b[i] += c1 - c0; e_ref[i] += e1 - e0
    tr["com_b"], tr["e_ref"] = com_b, e_ref
    return tr


def waist_early(tr, shift_s, t_from=8.5):
    """waist pitch plays `shift_s` seconds earlier from t_from on (q14'(t) = q14(t + shift)): the heavy torso has more time to follow the straightening before the hips extend."""
    tr = dict(tr)
    q = np.asarray(tr["q_ref"], float).copy()
    t = tvec(tr)
    src = np.asarray(tr["q_ref"], float)[:, 14]
    ts = np.minimum(t + shift_s, t[-1])
    shifted = np.interp(ts, t, src)
    w = smooth(t, t_from, t_from + 0.5)
    q[:, 14] = src * (1 - w) + shifted * w
    tr["q_ref"] = q
    return tr
