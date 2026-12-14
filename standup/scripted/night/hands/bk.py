"""Back get-up evaluation harness (night agent 'back'): rollouts of a plan through player_core.Player in the calibrated
MuJoCo sim, with asymmetry options, real-log initial states and IMU-acc / torque / roll metrics."""
import os, sys, math, json
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("GR00T_WBC_DIR", "/home/satiadmin/isaacsim/GR00T-WholeBodyControl")
os.environ["GSIM_SELFCOL"] = "1"      # robot self-collision ON (gsim default is off): required for the hand-to-body check
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
SC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SC))
import numpy as np
import mujoco
import hf_lib as H
from gsim import Sim, KP0, KD0, EFF
import player_core as PC
from player_core import Player, load_traj

LOGDIR = SC.parent / "robot_logs" / "2026-12-11"
RUNS = {"001958": "getup_run_20261212_001958", "002210": "getup_run_20261212_002210", "002637": "getup_run_20261212_002637"}


class FixedRng:
    """rng stub for Sim.reset_lying: first uniform = pitch offset, second = roll."""
    def __init__(self, pitch_off, roll, seed=0):
        self.v = [pitch_off, roll]
        self.r = np.random.default_rng(seed)

    def uniform(self, lo=0, hi=1, size=None):
        if size is None and self.v:
            return self.v.pop(0)
        return self.r.uniform(lo, hi, size)


def quat_to_gb(q):
    return PC.quat_to_rot(q).T @ np.array([0, 0, -1.0])


def fit_pitch_roll(quat_log):
    """pitch offset / roll for reset_lying such that the settled lying gravity direction matches the log's."""
    from scipy.optimize import least_squares
    gt = quat_to_gb(quat_log)
    def g(p):
        pitch, roll = -math.pi / 2 + p[0], p[1]
        qy, qp, qr, t, q = (np.zeros(4) for _ in range(5))
        mujoco.mju_axisAngle2Quat(qp, [0, 1, 0], pitch)
        mujoco.mju_axisAngle2Quat(qr, [0, 0, 1], roll)
        mujoco.mju_mulQuat(q, qp, qr)
        return quat_to_gb(q)
    r = least_squares(lambda p: g(p) - gt, [0, 0])
    return float(r.x[0]), float(r.x[1])


def make_sim(cond, yaw=0.0, asym=None, log=None):
    """cond: dict(rand, seed, noise). asym: dict(dy, dx, kpL, kpR, friction, kp_all). log: name of a real run (start state)."""
    asym = asym or {}
    rand = dict(cond.get("rand") or {})
    if "friction" in asym:
        rand["friction"] = asym["friction"]
    if "delay" in asym:
        rand["delay_steps"] = int(asym["delay"])
    ks = np.asarray(rand.get("kp_scale", np.ones(29)), float).copy()
    if "kpL" in asym:
        ks[0:6] *= asym["kpL"]
    if "kpR" in asym:
        ks[6:12] *= asym["kpR"]
    rand["kp_scale"] = ks
    sim = Sim(rand)
    if asym.get('ghost_floor'):
        for g in range(sim.m.ngeom):
            if any(k in sim.m.body(sim.m.geom_bodyid[g]).name for k in H.HAND_BODY_KEYS):
                sim.m.geom_contype[g] = 1; sim.m.geom_conaffinity[g] = 2
    if asym.get('hand') is not None:
        sim.hand_tgt = np.asarray(asym['hand'], float)
    if asym.get("dy") or asym.get("dx"):
        sim.m.body_ipos[sim.torso, 1] += asym.get("dy", 0.0)
        sim.m.body_ipos[sim.torso, 0] += asym.get("dx", 0.0)
        mujoco.mj_setConst(sim.m, sim.d)
    if log is None:
        rng = np.random.default_rng(cond["seed"])
        sim.reset_lying(rng, joint_noise=cond["noise"], yaw=yaw)
    else:
        z = np.load(LOGDIR / (RUNS[log] + ".npz"), allow_pickle=True)
        po, ro = fit_pitch_roll(z["quat"][100])
        sim.reset_lying(FixedRng(po, ro), joint_noise=0.0, yaw=0.0, q_lying=z["q"][100])
    return sim


_LEGB = {}


def leg_mask(sim):
    k = id(sim.m)
    if k not in _LEGB:
        m = sim.m
        mk = np.zeros(m.nbody, bool)
        for b in range(m.nbody):
            n = m.body(b).name
            if any(w in n for w in ("hip", "knee", "ankle")) and "hand" not in n:
                mk[b] = True
        _LEGB[k] = mk[m.geom_bodyid]
    return _LEGB[k]


def leg_floor_force(sim, mon):
    """(total normal force of leg-floor contacts, downward speed of the contacting leg body at a NEW contact (0 if not new))."""
    d = sim.d
    n = d.ncon
    if not n:
        sim._leg_prev = False
        return 0.0, 0.0
    g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
    lm = leg_mask(sim)
    sel = (mon.geom_floor[g1] & lm[g2]) | (mon.geom_floor[g2] & lm[g1])
    f = 0.0
    c6 = np.zeros(6)
    v = 0.0
    idx = np.nonzero(sel)[0]
    for i in idx:
        mujoco.mj_contactForce(sim.m, d, i, c6)
        f += abs(float(c6[0]))
    if len(idx) and not getattr(sim, "_leg_prev", False):
        v6 = np.zeros(6)
        for i in idx:
            b = sim.m.geom_bodyid[g1[i]] if mon.geom_floor[g2[i]] else sim.m.geom_bodyid[g2[i]]
            mujoco.mj_objectVelocity(sim.m, d, mujoco.mjtObj.mjOBJ_BODY, b, v6, 0)
            v = max(v, -float(v6[5]))
    sim._leg_prev = bool(len(idx))
    return f, v


def tick(sim, tgt, gain, dgain, mon):
    """H.step_mon + IMU acceleration estimate (body frame, specific force) per physics substep; returns (acc_last, acc_peak_norm)."""
    sim.gain = np.asarray(gain); sim.dgain = np.asarray(dgain)
    tgt = np.clip(tgt, sim.lo, sim.hi)
    dtp = sim.m.opt.timestep
    tmax = np.zeros(29)
    d = sim.d
    v_start = d.qvel[0:3].copy()
    pk = 0.0
    a = np.zeros(3)
    fl = 0.0
    vl = 0.0
    for k in range(sim.n_sub):
        sim.cmd_queue.append(tgt)
        use = sim.cmd_queue[0] if len(sim.cmd_queue) > sim.delay else sim.cmd_queue[-1]
        if len(sim.cmd_queue) > sim.delay:
            sim.cmd_queue.pop(0)
        sim._pd(use)
        v0 = d.qvel[0:3].copy()
        mujoco.mj_step(sim.m, d)
        a = (d.qvel[0:3] - v0) / dtp + np.array([0, 0, 9.81])
        a = sim.R().T @ a
        pk = max(pk, float(np.linalg.norm(a)))
        f_, v_ = leg_floor_force(sim, mon)
        fl, vl = max(fl, f_), max(vl, v_)
        tmax = np.maximum(tmax, np.abs(sim.tau))
        mon.substep(sim, dtp)
    mon.tick(sim, tmax, sim.n_sub * dtp)
    sim.tgt = tgt
    # mean acceleration over the whole tick (what a 50 Hz-filtered IMU would show): from the velocity change over the tick
    am = (d.qvel[0:3] - v_start) / (sim.n_sub * dtp) + np.array([0, 0, 9.81])
    am = float(np.linalg.norm(sim.R().T @ am))
    tick.last = (am, fl, vl)
    return float(np.linalg.norm(a)), pk


def rollout(traj, cond, yaw=0.0, asym=None, log=None, hold=3.0, player_cls=None, t_max=None, keep=True, margin=0.0, probe=None):
    """margin > 0 (design time): hand geoms get geom_margin += margin and geom_gap = margin, so contacts are DETECTED within `margin` m but
    stay inactive (no force) until the original distance; the Monitor then counts t_floor / t_self as time with a hand closer than `margin`
    to the floor / the robot (clearance, not touch). margin = 0: the plain contact monitor used for the pass test."""
    sim = make_sim(cond, yaw, asym, log)
    mon = H.Monitor(sim, np.ones(29))
    if margin > 0:
        for g in np.nonzero(mon.geom_hand)[0]:
            sim.m.geom_margin[g] += margin
            sim.m.geom_gap[g] = margin
    pl = (player_cls or Player)(traj)
    pl.start(sim.q(), 0.0)
    T = (traj["t_end"] * (1 + int(traj.get("retry_max", 0))) if t_max is None else t_max) + hold
    t_done = None
    n = int(round(T / 0.02))
    keys = ("t", "z", "tilt", "roll", "pitch", "gyro", "acc", "accpk", "accm", "legf", "vland", "tauhip", "taukn", "q", "ph", "tfl", "tse")
    L = {k: [] for k in keys}
    abort = None
    for i in range(n):
        t = i * 0.02
        q, dq = sim.q(), sim.dq()
        cmd = pl.step(t, q, dq, sim.d.qpos[3:7].copy(), sim.gyro())
        if cmd["abort"]:
            abort = cmd["abort"]; break
        if cmd["done"] and t_done is None:
            t_done = t
        if t_done is not None and t >= t_done + hold - 1e-9:
            break
        if cmd.get("hand_q") is not None:
            sim.hand_tgt = cmd["hand_q"]
        a, pk = tick(sim, cmd["q"], cmd["kp"] / KP0, cmd["kd"] / KD0, mon)
        if probe is not None:
            probe(sim, t, cmd)
        R = sim.R()
        L["t"].append(t); L["z"].append(sim.pelvis_z()); L["tilt"].append(sim.tilt_deg())
        L["roll"].append(math.degrees(math.atan2(R[2, 1], R[2, 2]))); L["pitch"].append(math.degrees(math.asin(-np.clip(R[2, 0], -1, 1))))
        L["gyro"].append(float(np.linalg.norm(sim.gyro()))); L["acc"].append(a); L["accpk"].append(pk); L["accm"].append(tick.last[0]); L["legf"].append(tick.last[1]); L["vland"].append(tick.last[2])
        L["tauhip"].append(sim.tau[[0, 6]].copy()); L["taukn"].append(sim.tau[[3, 9]].copy())
        L["q"].append(sim.q()); L["ph"].append(cmd["phase"]); L["tfl"].append(mon.t_floor); L["tse"].append(mon.t_self)
    L = {k: np.array(v) for k, v in L.items() if k != "ph"} | {"ph": L["ph"]}
    res = summarize(L, mon, abort, pl)
    if keep:
        res["L"] = L
    return res


def summarize(L, mon, abort, pl, t_ready=None):
    t, z, tilt = L["t"], L["z"], L["tilt"]
    if len(t) == 0:
        return {"stood": False, "fall": True, "abort": abort}
    stood = bool(abort is None and z[-1] > 0.70 and tilt[-1] < 5.0)
    late = t > 6.0
    fall = bool(abort is not None or (tilt[late] > 60).any() if late.any() else True)
    s = mon.summary()
    iu = np.nonzero(t < 5.0)[0]
    res = {"stood": stood, "fall": fall, "abort": abort, "retries": getattr(pl, "retries", 0), "t_floor": s["t_floor"], "t_self": s["t_self"],
           "self_pairs": s["self_pairs"], "z_end": float(z[-1]), "tilt_end": float(tilt[-1]),
           "acc_peak_tick": float(L["acc"][iu].max()), "acc_peak_sub": float(L["accpk"][iu].max()), "acc_peak_mean": float(L["accm"][iu].max()), "legf_peak": float(L["legf"][iu].max()), "vland": float(L["vland"][(t > 1.45) & (t < 4.0)].max()),
           "hip_tau_max": float(np.abs(L["tauhip"]).max()), "zmax": float(z.max())}
    # stance quality over the last 2 s
    k = int(2.0 / 0.02)
    res["roll_amp_end"] = float(np.abs(L["roll"][-k:] - np.mean(L["roll"][-k:])).max()) if len(t) > k else None
    res["gyro_rms_end"] = float(np.sqrt(np.mean(L["gyro"][-k:] ** 2))) if len(t) > k else None
    res["ok"] = bool(stood and not fall and s["t_floor"] == 0 and s["t_self"] == 0)
    return res


def run_set(traj_path, conds, asym=None, procs=8, **kw):
    from multiprocessing import Pool
    args = [(traj_path, c, y, asym, kw) for c, y in conds]
    with Pool(procs) as p:
        return p.starmap(_job, args)


def _job(traj_path, c, y, asym, kw):
    tr = load_traj(traj_path) if isinstance(traj_path, (str, Path)) else traj_path
    r = rollout(tr, c, y, asym, keep=False, **kw)
    return r


# ---------------------------------------------------------------- eval sets (fixed seeds)
SETS = {
    "E0": dict(seed=101, asym=None),
    "E1": dict(seed=101, asym=dict(dy=0.02, kpL=0.95)),                         # forward-jackknife-prone (reproduces 002210's mode in sim)
    "E2": dict(seed=101, asym=dict(dy=-0.015, kpR=0.9)),                        # COM right + right leg weak
    "E3": dict(seed=101, asym=dict(dy=0.015, kpL=0.88, friction=0.6)),          # COM left + left leg weak + friction 0.6
    "D4": dict(seed=101, asym=dict(delay=4)),                                   # command latency 20 ms (reproduces the robot's stance limit cycle with candA9)
    "F0": dict(seed=202, asym=None),                                            # fresh unseen
    "U0": dict(seed=303, asym=None),                                            # unseen after the plan was frozen
    "U1": dict(seed=303, asym=dict(dy=0.02, kpL=0.95)),
    "U2": dict(seed=404, asym=dict(dy=-0.015, kpR=0.9, friction=0.6)),
}


def set_conditions(name):
    s = SETS[name]
    return H.conditions(s["seed"], 20, cal=True), s["asym"]


def eval_sets(traj_path, names=("E0", "E1", "E2", "E3"), procs=8, verbose=True, **kw):
    out = {}
    for n in names:
        cs, asym = set_conditions(n)
        R = run_set(traj_path, cs, asym, procs=procs, **kw)
        out[n] = R
        if verbose:
            print(fmt_set(n, R), flush=True)
    return out


def fmt_set(n, R):
    ok = sum(r["ok"] for r in R)
    st = sum(r["stood"] for r in R); fa = sum(r["fall"] for r in R)
    tf = np.array([r.get("t_floor", 0) for r in R]); ts = np.array([r.get("t_self", 0) for r in R])
    return (f"{n}: ok {ok}/{len(R)} stood {st} falls {fa} hand-floor>0 {int((tf>0).sum())} (max {tf.max():.2f}s) hand-self>0 {int((ts>0).sum())} (max {ts.max():.2f}s)"
           f" retries {sum(r.get('retries',0) for r in R)} acc_tick_pk med {np.median([r.get('acc_peak_tick',0) for r in R]):.1f}"
           f" hipTau max {max(r.get('hip_tau_max',0) for r in R):.0f} fail idx {[i for i,r in enumerate(R) if not r['ok']]}")
