"""Hands-free get-up tooling (family A): constraint monitor + closed-loop episode through player_core.Player.

Constraints checked every physics substep (4 per 20 ms tick) / control tick:
 (1) no floor contact of wrist_pitch/wrist_yaw/hand_* links, min distance of those links' mesh vertices to the floor (z) >= 3 cm
 (2) no contact (any geom pair) involving a hand/wrist_pitch/wrist_yaw body and another robot body
 (3) per arm motor (14): seconds with |tau| >= 0.9 effort (stock; shoulder pitch also with 0.6 effective scale), and wrist motors at a limit
 (4) runner velocity fault 0.9 x speed limit, ends in SONIC default (gate)
"""
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "runner"))
from gsim import Sim, EFF, KP0, KD0, VEL, JOINTS  # noqa: E402
from opt_stage import sample_cond  # noqa: E402
from player_core import Player, JOINT_RANGE  # noqa: E402
from evaluate import VEL_LIM  # noqa: E402
import gate_spec as GS  # noqa: E402

ARM = np.r_[15:29]
SHP = np.array([15, 22])          # shoulder pitch
WRIST = np.array([19, 20, 21, 26, 27, 28])
HAND_BODY_KEYS = ("wrist_pitch", "wrist_yaw", "hand")
CLEAR_MIN = 0.03
SH_EFF_SCALE = float(os.environ.get("HF_SH_SCALE", "0.6"))   # stand-in until calib.json: effective shoulder pitch effort


class Monitor:
    def __init__(self, sim, eff_scale=None):
        m = sim.m
        self.m = m
        body_hand = np.zeros(m.nbody, bool)
        for b in range(m.nbody):
            n = m.body(b).name
            if any(k in n for k in HAND_BODY_KEYS):
                body_hand[b] = True
        self.body_hand = body_hand
        self.geom_hand = body_hand[m.geom_bodyid]
        self.geom_floor = m.geom_bodyid == 0     # the XML's own plane and the one gsim adds
        self.geom_robot = ~self.geom_floor
        # mesh vertices of hand-set geoms (subsampled)
        self.vg, self.vv = [], []
        for g in range(m.ngeom):
            if self.geom_hand[g] and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                me = m.geom_dataid[g]
                a, n = m.mesh_vertadr[me], m.mesh_vertnum[me]
                v = m.mesh_vert[a:a + n]
                self.vg.append(g)
                self.vv.append(v[::max(1, n // 120)].copy())
        self.eff_scale = np.ones(29) if eff_scale is None else np.asarray(eff_scale, float)
        self.reset()

    def reset(self):
        self.t_floor = 0.0           # s with a hand/wrist floor contact
        self.f_floor_peak = 0.0
        self.t_self = 0.0            # s with a hand/wrist self contact
        self.min_clear = 9.9
        self.t_clear = 0.0           # s with clearance < 3 cm
        self.t90 = np.zeros(29)      # s with |tau| >= 0.9 effort (stock)
        self.t90c = np.zeros(29)     # s with |tau| >= 0.9 effort with the effective (scaled) effort
        self.t_lim = np.zeros(29)    # s at a joint limit (wrist)
        self.tau_peak = np.zeros(29)
        self.heat = np.zeros(29)     # integral (tau/effort)^2 dt (D's heat proxy; real run 2 left shoulder pitch 3.47, target <= 2.08)
        self.self_pairs = {}
        self.clear_log = []

    def substep(self, sim, dtp):
        d, m = sim.d, self.m
        n = d.ncon
        if n:
            g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
            h1, h2 = self.geom_hand[g1], self.geom_hand[g2]
            fl = (self.geom_floor[g1] & h2) | (self.geom_floor[g2] & h1)
            if fl.any():
                self.t_floor += dtp
                c6 = np.zeros(6)
                for i in np.nonzero(fl)[0]:
                    mujoco.mj_contactForce(m, d, i, c6)
                    self.f_floor_peak = max(self.f_floor_peak, abs(float(c6[0])))
            sc = (h1 & self.geom_robot[g2]) | (h2 & self.geom_robot[g1])
            sc &= ~fl
            if sc.any():
                self.t_self += dtp
                for i in np.nonzero(sc)[0][:3]:
                    k = m.body(m.geom_bodyid[g1[i]]).name + "|" + m.body(m.geom_bodyid[g2[i]]).name
                    self.self_pairs[k] = self.self_pairs.get(k, 0) + 1

    def tick(self, sim, tau_max_abs, dtc):
        """once per control tick: clearance, effort."""
        d = sim.d
        mc = 9.9
        for g, v in zip(self.vg, self.vv):
            z = (d.geom_xpos[g][2] + v @ d.geom_xmat[g].reshape(3, 3)[2])
            mc = min(mc, float(z.min()))
        self.min_clear = min(self.min_clear, mc)
        if mc < CLEAR_MIN:
            self.t_clear += dtc
        fr = tau_max_abs / EFF
        self.tau_peak = np.maximum(self.tau_peak, fr)
        self.heat += dtc * fr ** 2
        self.t90 += dtc * (fr >= 0.9)
        self.t90c += dtc * (tau_max_abs / (EFF * self.eff_scale) >= 0.9)
        q = sim.q()
        atlim = (q <= JOINT_RANGE[:, 0] + 0.03) | (q >= JOINT_RANGE[:, 1] - 0.03)
        self.t_lim += dtc * atlim

    def summary(self):
        arm = ARM
        return {"t_floor": round(self.t_floor, 2), "t_self": round(self.t_self, 2), "min_clear": round(self.min_clear, 3),
                "t_clear": round(self.t_clear, 2), "f_floor_peak": round(self.f_floor_peak, 1), "arm_t90_max": round(float(self.t90[arm].max()), 2),
                "arm_t90c_max": round(float(self.t90c[arm].max()), 2),
                "arm_t90c_which": int(arm[int(np.argmax(self.t90c[arm]))]),
                "wrist_lim_max": round(float(self.t_lim[WRIST].max()), 2),
                "heat_arm_max": round(float(self.heat[arm].max()), 2), "heat_sh_max": round(float(self.heat[SHP].max()), 2),
                "sh_peak": round(float(self.tau_peak[SHP].max()), 2),
                "self_pairs": dict(list(self.self_pairs.items())[:4])}


def eff_scale_from(cal=None):
    s = np.ones(29)
    s[SHP] = SH_EFF_SCALE
    return s


def step_mon(sim, tgt, gain, dgain, mon):
    """sim.step with the monitor per physics substep."""
    sim.gain = np.asarray(gain)
    sim.dgain = np.asarray(dgain)
    tgt = np.clip(tgt, sim.lo, sim.hi)
    dtp = sim.m.opt.timestep
    tmax = np.zeros(29)
    for k in range(sim.n_sub):
        sim.cmd_queue.append(tgt)
        use = sim.cmd_queue[0] if len(sim.cmd_queue) > sim.delay else sim.cmd_queue[-1]
        if len(sim.cmd_queue) > sim.delay:
            sim.cmd_queue.pop(0)
        sim._pd(use)
        mujoco.mj_step(sim.m, sim.d)
        tmax = np.maximum(tmax, np.abs(sim.tau))
        mon.substep(sim, dtp)
    mon.tick(sim, tmax, sim.n_sub * dtp)
    sim.tgt = tgt


def run(traj, cond, yaw, hold=3.0, mon_scale=None, log=False, early=None, t_stop=None):
    sim = Sim(cond["rand"])
    rng = np.random.default_rng(cond["seed"])
    sim.reset_lying(rng, joint_noise=cond["noise"], yaw=yaw)
    mon = Monitor(sim, mon_scale if mon_scale is not None else eff_scale_from())
    pl = Player(traj)
    pl.start(sim.q(), 0.0)
    T = traj["t_end"] * (1 + int(traj.get("retry_max", 0))) + hold
    n = int(round(T / 0.02))
    L = {k: [] for k in ("z", "tilt", "jv", "vr", "q", "com", "tau")}
    gs = {"f": None}
    gate_run = []
    done_f = []
    t_done = None
    abort = None
    for i in range(n):
        t = i * 0.02
        q, dq = sim.q(), sim.dq()
        quat, gyro = sim.d.qpos[3:7].copy(), sim.gyro()
        cmd = pl.step(t, q, dq, quat, gyro)
        if cmd["abort"]:
            abort = cmd["abort"]
            break
        step_mon(sim, cmd["q"], cmd["kp"] / KP0, cmd["kd"] / KD0, mon)
        dqn, qn = sim.dq(), sim.q()
        tilt, z, gy = sim.tilt_deg(), sim.pelvis_z(), sim.gyro()
        L["z"].append(z)
        L["tilt"].append(tilt)
        L["jv"].append(float(np.abs(dqn).max()))
        L["vr"].append(float(np.max(np.abs(dqn) / VEL_LIM)))
        if log:
            L["q"].append(qn)
            L["com"].append(sim.com())
            L["tau"].append(sim.tau.copy())
        gs["f"] = GS.lowpass(gs["f"], dqn, GS.GATE.dq_lowpass)
        gate_run.append(GS.gate_good(GS.GATE, GS.gate_values(gs["f"], qn, gy, tilt, z)))
        done_f.append(cmd["done"])
        if cmd["done"] and t_done is None:
            t_done = t
        if t_done is not None and t >= t_done + hold - 1e-9:
            break
        if t_stop is not None and t >= t_stop:
            break
        if early is not None and i == int(early[0] / 0.02) and z < early[1]:
            abort = "early: pelvis z %.2f < %.2f at %.1f s" % (z, early[1], early[0])
            break
    z, tilt, jv = (np.array(L[k]) for k in ("z", "tilt", "jv"))
    k3 = int(3.0 / 0.02)
    ok = bool(abort is None and len(z) >= k3 and t_done is not None and (z[-k3:] >= 0.73).all() and (tilt[-k3:] < 10).all()
              and jv[-25:].max() < 0.5)
    gate_ok = False
    if t_done is not None:
        run_, i0 = 0, int(np.argmax(done_f))
        for j in range(len(gate_run)):
            run_ = run_ + 1 if gate_run[j] else 0
            if run_ >= 25 and j >= i0:
                gate_ok = True
                break
    w = 50
    zs = max([float(z[i:i + w].min()) for i in range(0, max(1, len(z) - w), 5)] or [0.0]) if len(z) else 0.0
    res = {"zs": round(zs, 3), "ok": ok, "gate_ok": bool(gate_ok and ok), "abort": abort, "retries": pl.retries, "vr_max": round(float(max(L["vr"] or [0])), 3),
           "z_end": float(z[-1]) if len(z) else 0.0, "t_total": len(z) * 0.02}
    res.update(mon.summary())
    res["sat_free"] = bool(res["t_floor"] == 0 and res["t_self"] == 0 and res["t_clear"] == 0 and res["arm_t90c_max"] <= 1.0
                           and res["arm_t90_max"] <= 1.0 and res["wrist_lim_max"] <= 1.0 and res["vr_max"] < 0.9)
    res["pass"] = bool(res["ok"] and res["gate_ok"] and res["sat_free"])
    if log:
        res["L"] = L
    res["mon"] = mon
    return res


def cal_cond(c):
    """M1 calibration (board/calib.json): torso +3.5 kg, randomised dmass re-centred. Returns a new cond."""
    c = dict(c)
    r = dict(c["rand"])
    if r:
        r["dmass"] = 3.5 + 0.5 * (float(r.get("dmass", 1.0)) - 1.0)
    else:
        r["dmass"] = 3.5
    c["rand"] = r
    return c


def conditions(seed, n, cal=False):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        c = sample_cond(rng)
        out.append((cal_cond(c) if cal else c, float(rng.uniform(-math.pi, math.pi))))
    return out
