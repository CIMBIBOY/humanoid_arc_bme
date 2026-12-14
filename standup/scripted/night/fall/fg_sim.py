"""Fall-protection harness (MuJoCo, CPU): stand reset, push generator, rollout with an optional fall guard, impact metrics.

Standing = the last row of getup_v9.npz held by the Player (balancer on), exactly what the real robot runs at the end of a
get-up. Pushes = external force on the torso (xfrc_applied) for a short time. Metrics per rollout: hand contacts (hf_lib
Monitor t_floor / t_self), peak contact force and acceleration of head / torso / pelvis, joint torques vs EFF, hand speed.
"""
import os
import sys
import math
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("GR00T_WBC_DIR", "/home/satiadmin/isaacsim/GR00T-WholeBodyControl")
import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
SCR = HERE.parent.parent
sys.path.insert(0, str(SCR))
import hf_lib as H  # noqa: E402
from gsim import Sim, KP0, KD0, EFF, place_on_feet  # noqa: E402
from player_core import load_traj, Player  # noqa: E402

PLAN = str(SCR / "traj" / "getup_v9.npz")
HEAD_LOCAL = np.array([0.007, 0.0, 0.375])
HAND_KEYS = H.HAND_BODY_KEYS


def make_cond(c, selfcol=True, friction=None, dy=0.0, kpL=1.0):
    """cond dict from H.conditions (first element) -> Sim kwargs. selfcol: robot-robot contacts on (the t_self check needs it)."""
    c = dict(c)
    r = dict(c["rand"] or {})
    if selfcol:
        r["self_collision"] = True
    if friction is not None:
        r["friction"] = friction
    if kpL != 1.0:
        ks = np.asarray(r.get("kp_scale", np.ones(29)), float).copy()
        ks[0:6] *= kpL
        r["kp_scale"] = ks.tolist()
    c["rand"] = r
    c["dy"] = dy
    return c


class Rig:
    """One standing episode: sim + Player hold + metric accumulators."""

    def __init__(self, cond, plan=None):
        self.cond = cond
        self.tr = plan or load_traj(PLAN)
        if os.environ.get('FG_WRIST'):
            self.tr = dict(self.tr)
            qr = np.array(self.tr['q_ref'], float)
            w = float(os.environ['FG_WRIST'])
            qr[-1, 19], qr[-1, 26] = w, -w
            if os.environ.get('FG_WP'): qr[-1, 20], qr[-1, 27] = float(os.environ['FG_WP']), float(os.environ['FG_WP'])
            if os.environ.get('FG_WY'): qr[-1, 21], qr[-1, 28] = float(os.environ['FG_WY']), -float(os.environ['FG_WY'])
            self.tr['q_ref'] = qr
        if os.environ.get('FG_ARM_ROLL'):      # experiment: stand with the arms abducted (hands further from the hip links)
            self.tr = dict(self.tr)
            qr = np.array(self.tr['q_ref'], float)
            qr[-1, 16], qr[-1, 23] = float(os.environ['FG_ARM_ROLL']), -float(os.environ['FG_ARM_ROLL'])
            self.tr['q_ref'] = qr
        sim = Sim(cond["rand"])
        self.sim = sim
        if os.environ.get('FG_STAND_ARM'):     # opt-in stand-pose variant "sp,sr,el[,wr[,sy]]" (right arm mirrored) + COM point shift of the balancer
            v = [float(x) for x in os.environ['FG_STAND_ARM'].split(',')] + [0.0, 0.0]
            self.tr = dict(self.tr); qr = np.array(self.tr['q_ref'], float); q_old = qr[-1].copy()
            qr[-1, [15, 16, 17, 18, 19]] = [v[0], v[1], v[4], v[2], v[3]]; qr[-1, [22, 23, 24, 25, 26]] = [v[0], -v[1], -v[4], v[2], -v[3]]
            m_, d_ = sim.m, sim.d
            def comp(q):
                d_.qpos[sim.qadr] = q; mujoco.mj_kinematics(m_, d_)
                ms = m_.body_mass; c_ = (ms[:, None] * d_.xipos).sum(0) / ms.sum(); return d_.xmat[sim.pelvis].reshape(3, 3).T @ (c_ - d_.xpos[sim.pelvis])
            cb = np.array(self.tr['com_b'], float); cb[-1] += comp(qr[-1]) - comp(q_old)
            self.tr['q_ref'] = qr; self.tr['com_b'] = cb
        m, d = sim.m, sim.d
        if cond.get("dy"):
            m.body_ipos[sim.torso, 1] += cond["dy"]
            mujoco.mj_setConst(m, d)
        mujoco.mj_resetData(m, d)
        place_on_feet(m, d, sim.qadr, self.tr["q_ref"][-1])
        d.qpos[2] += 0.002
        mujoco.mj_forward(m, d)
        sim.tgt = sim.q()
        self.pl = Player(self.tr)
        self.pl.start(sim.q(), -100.0)
        self.mon = H.Monitor(sim, np.ones(29))
        self.t = 0.0
        self.q_cmd = sim.q()
        # metric state
        self.fl_geom = m.ngeom - 1
        self.gb = m.geom_bodyid
        self.b_torso, self.b_pelvis = sim.torso, sim.pelvis
        hb = [b for b in range(m.nbody) if any(k in m.body(b).name for k in HAND_KEYS)]
        self.hand_b = np.array(hb)
        self.foot_b = np.array(sorted(sim.foot_bodies))
        self.shin_b = np.array([m.body("left_knee_link").id, m.body("right_knee_link").id,
                                m.body("left_ankle_pitch_link").id, m.body("right_ankle_pitch_link").id])
        self.reset_metrics()
        self.vbuf = []
        self.xf = np.zeros(6)
        self.push = None

    # ---------------------------------------------------------------- metrics
    def reset_metrics(self):
        self.f_peak = {"torso": 0.0, "pelvis": 0.0, "arm": 0.0, "thigh_knee": 0.0, "hand": 0.0}
        self.a_head, self.a_torso, self.a_pelvis = [], [], []
        self.tau_peak = np.zeros(29)
        self.tau_sat_t = np.zeros(29)
        self.ext_peak = np.zeros(29)     # |qfrc_constraint| on the joint dofs / EFF: external load that a motor would see
        self.hand_v_peak = 0.0
        self.t_first = None             # first non-foot floor contact
        self.first_body = None
        self.v_imp_torso = 0.0
        self.mon.reset()
        self.contact_log = {}

    def _point_vel(self, b, local):
        m, d = self.sim.m, self.sim.d
        res = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, res, 0)   # world frame, at the body COM (xipos)
        R = d.xmat[b].reshape(3, 3)
        r = R @ local - (d.xipos[b] - d.xpos[b])
        return res[3:] + np.cross(res[:3], r)

    def _substep_metrics(self, t, dtp):
        sim = self.sim
        m, d = sim.m, sim.d
        tf0, ts0 = self.mon.t_floor, self.mon.t_self
        self.mon.substep(sim, dtp)
        if (self.mon.t_floor > tf0 or self.mon.t_self > ts0) and getattr(self, 'first_hand', None) is None:
            nn = d.ncon
            names = []
            for i in range(nn):
                a, b = m.body(self.gb[d.contact.geom1[i]]).name, m.body(self.gb[d.contact.geom2[i]]).name
                if any(k in a + b for k in HAND_KEYS):
                    names.append(a + '|' + b)
            self.first_hand = (round(t, 3), names[:4], 'floor' if self.mon.t_floor > tf0 else 'self')
        n = d.ncon
        if n:
            g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
            f1, f2 = self.gb[g1] == 0, self.gb[g2] == 0
            isfl = f1 | f2
            if isfl.any():
                c6 = np.zeros(6)
                per = {}
                for i in np.nonzero(isfl)[0]:
                    b = self.gb[g2[i]] if f1[i] else self.gb[g1[i]]
                    if b in self.foot_b:
                        continue
                    mujoco.mj_contactForce(m, d, i, c6)
                    per[int(b)] = per.get(int(b), 0.0) + abs(float(c6[0]))
                for b, f in per.items():
                    nm = m.body(b).name
                    self.contact_log[nm] = max(self.contact_log.get(nm, 0.0), f)
                    if self.t_first is None and f > 1.0:
                        self.t_first = t
                        self.first_body = nm
                        self.v_imp_torso = float(np.linalg.norm(self._point_vel(self.b_torso, np.zeros(3))))
                    if b == self.b_torso:
                        k = "torso"
                    elif b == self.b_pelvis:
                        k = "pelvis"
                    elif b in self.hand_b:
                        k = "hand"
                    elif "shoulder" in m.body(b).name or "elbow" in m.body(b).name or "wrist_roll" in m.body(b).name:
                        k = "arm"
                    else:
                        k = "thigh_knee"
                    self.f_peak[k] = max(self.f_peak[k], f)
        # accelerations by finite difference of point velocity (5 ms), 3-sample mean (15 ms)
        v = np.concatenate([self._point_vel(self.b_torso, HEAD_LOCAL), self._point_vel(self.b_torso, np.zeros(3)),
                            self._point_vel(self.b_pelvis, np.zeros(3))])
        if self.vbuf:
            a = (v - self.vbuf[-1]) / dtp
            self.a_head.append(a[0:3]); self.a_torso.append(a[3:6]); self.a_pelvis.append(a[6:9])
        self.vbuf.append(v)
        if len(self.vbuf) > 2:
            self.vbuf.pop(0)
        self.tau_peak = np.maximum(self.tau_peak, np.abs(sim.tau) / EFF)
        self.tau_sat_t += dtp * (np.abs(sim.tau) >= 0.98 * EFF)
        self.ext_peak = np.maximum(self.ext_peak, np.abs(d.qfrc_constraint[sim.dadr]) / EFF)

    def step(self, tgt, kp, kd):
        """one 50 Hz tick: command (q targets, kp, kd absolute), with push force and metrics."""
        sim = self.sim
        d = sim.d
        sim.gain = np.asarray(kp) / KP0
        sim.dgain = np.asarray(kd) / KD0
        tgt = np.clip(tgt, sim.lo, sim.hi)
        dtp = sim.m.opt.timestep
        for k in range(sim.n_sub):
            tt = self.t + k * dtp
            d.xfrc_applied[self.b_torso, :3] = 0.0
            d.xfrc_applied[self.b_pelvis, :3] = 0.0
            if self.push is not None:
                F, t0, dur, dirw, z = self.push
                if t0 <= tt < t0 + dur:
                    d.xfrc_applied[self.b_pelvis if z else self.b_torso, :3] = F * np.array([math.cos(dirw), math.sin(dirw), 0.0])
            sim.cmd_queue.append(tgt)
            use = sim.cmd_queue[0] if len(sim.cmd_queue) > sim.delay else sim.cmd_queue[-1]
            if len(sim.cmd_queue) > sim.delay:
                sim.cmd_queue.pop(0)
            sim._pd(use)
            mujoco.mj_step(sim.m, d)
            self._substep_metrics(tt + dtp, dtp)
        sim.tgt = tgt
        # hand speed once per tick
        for b in self.hand_b[:: 1]:
            if "wrist_yaw" in sim.m.body(b).name or "hand_middle_0" in sim.m.body(b).name or "wrist_pitch" in sim.m.body(b).name:
                v = self._point_vel(b, np.zeros(3))
                self.hand_v_peak = max(self.hand_v_peak, float(np.linalg.norm(v)))
        self.mon.tick(sim, np.abs(sim.tau), sim.n_sub * dtp)
        self.t += sim.n_sub * dtp

    def measure(self):
        sim = self.sim
        return sim.q(), sim.dq(), sim.d.qpos[3:7].copy(), sim.gyro()

    def summary(self):
        s = self.mon.summary()
        g = 9.81
        def peak15(a):
            if len(a) < 3:
                return 0.0
            A = np.linalg.norm(np.array(a), axis=1)
            k = np.convolve(A, np.ones(3) / 3, mode="valid")
            return float(k.max() / g)
        s.update(f_torso=round(self.f_peak["torso"], 0), f_pelvis=round(self.f_peak["pelvis"], 0), f_arm=round(self.f_peak["arm"], 0),
                 f_knee=round(self.f_peak["thigh_knee"], 0), f_hand=round(self.f_peak["hand"], 0),
                 a_head=round(peak15(self.a_head), 1), a_torso=round(peak15(self.a_torso), 1), a_pelvis=round(peak15(self.a_pelvis), 1),
                 tau_over=round(float(self.tau_peak.max()), 3), tau_sat_s=round(float(self.tau_sat_t.max()), 3),
                 ext_peak=round(float(self.ext_peak.max()), 2), ext_which=int(np.argmax(self.ext_peak)),
                 hand_v=round(self.hand_v_peak, 2), t_first=self.t_first, first_body=self.first_body,
                 v_imp=round(self.v_imp_torso, 2))
        return s


def end_pose(quat):
    """supine / prone / side / upright from the pelvis axes (w,x,y,z)."""
    from balance import quat_to_rot
    R = quat_to_rot(quat)
    ax, ay, az = R[2, 0], R[2, 1], R[2, 2]       # world-up components of the pelvis x (forward), y (left), z (up) axes
    if az > 0.8:
        return "upright"
    if ax > 0.6:
        return "supine"      # pelvis x (forward) axis points up -> lying on the back
    if ax < -0.6:
        return "prone"
    if abs(ay) > 0.6:
        return "side_L" if ay < 0 else "side_R"   # left side up (ay>0) means lying on the right
    return "other"


def run_episode(cond, push=None, body=0, guard=None, T_after=4.0, t_push=1.0, settle=1.0, log=False, plan=None, reset_on=None, reset_delay=0.0):
    """stand `settle` s, push at t_push (push = (F N, dur s, dir rad in robot frame) or None), run T_after s after the push.
    guard: object with step(t,q,dq,quat,gyro,q_cmd=...) -> None or dict(q,kp,kd) and .state; None = no reflex."""
    rig = Rig(cond, plan)
    if push is not None:
        F, dur, ang = push
        rig.push = (F, t_push, dur, ang, body)
    n = int(round((t_push + T_after) / 0.02))
    L = {"tilt": [], "z": [], "state": [], "t_fire": None}
    mon_reset_t = t_push - 0.1
    reset_done = False
    for i in range(n):
        t = i * 0.02
        q, dq, quat, gyro = rig.measure()
        if not reset_done and t >= mon_reset_t:
            rig.reset_metrics()
            reset_done = True
        cmd = None
        if guard is not None:
            cmd = guard.step(t, q, dq, quat, gyro, q_cmd=rig.q_cmd)
        if cmd is not None and cmd.get("mask") is not None:       # partial takeover (alert): only the masked joints
            c = rig.pl.step(t, q, dq, quat, gyro)
            mk = cmd["mask"]
            tgt, kp, kd = c["q"].copy(), c["kp"].copy(), c["kd"].copy()
            tgt[mk], kp[mk], kd[mk] = cmd["q"][mk], cmd["kp"][mk], cmd["kd"][mk]
        elif cmd is not None:
            tgt, kp, kd = cmd["q"], cmd["kp"], cmd["kd"]
            if L["t_fire"] is None:
                L["t_fire"] = t
        else:
            c = rig.pl.step(t, q, dq, quat, gyro)
            tgt, kp, kd = c["q"], c["kp"], c["kd"]
        rig.q_cmd = tgt
        if reset_on is not None and guard is not None and guard.state == reset_on and t - guard._t_land >= reset_delay and not L.get("_rst"):
            rig.reset_metrics()
            L["_rst"] = True
        rig.step(tgt, kp, kd)
        L["tilt"].append(rig.sim.tilt_deg()); L["z"].append(rig.sim.pelvis_z())
        if guard is not None:
            L["state"].append(guard.state)
    res = rig.summary()
    quat = rig.sim.d.qpos[3:7].copy()
    res["end_pose"] = end_pose(quat)
    res["tilt_end"] = round(float(L["tilt"][-1]), 1)
    res["z_end"] = round(float(L["z"][-1]), 3)
    res["tilt_max"] = round(float(max(L["tilt"])), 1)
    res["fell"] = bool(max(L["tilt"][int(t_push / 0.02):] or [0]) > 45 and L["z"][-1] < 0.5)
    res["t_fire"] = L["t_fire"] if L["t_fire"] is None else round(L["t_fire"] - t_push, 2)
    res["hand_ok"] = bool(res["t_floor"] == 0 and res["t_self"] == 0)
    if log:
        res["L"] = L
    res["rig"] = rig
    return res
