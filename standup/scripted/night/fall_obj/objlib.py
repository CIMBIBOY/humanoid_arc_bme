"""Held object for the fall guard (night/fall_obj). Nothing outside night/fall_obj is edited; the pieces are patched in at import time (class level).
  - build_model_obj: copy of night/trip/env.build_model_ext + a 0.3 kg box (8 x 8 x 12 cm) = free body welded (equality constraint) to right_wrist_yaw_link.
    The box collides ONLY with the world geoms (floor, obstacle boxes, bumps; collision bit 4) -- not with the robot (no hand/body/arm contact, a limitation).
  - CARRY_R: right-arm carry pose (hand in front of the belly, box upright), left arm stays at the stand posture.
  - L.Episode.hands patched: ev["hands"] gets t_obj (s with an object-world contact), n_obj (contact ticks), f_obj (peak normal force N).
  - build_item_obj: mix_h.build_item with the carry pose + object placed in the hand (set OBJ=0 to build WITHOUT the object, for the reference).
"""
import os, sys, copy, math
HERE = os.path.dirname(os.path.abspath(__file__))
FALL = os.path.abspath(os.path.join(HERE, '..', 'fall'))
os.environ.setdefault("GR00T_WBC_DIR", "/home/satiadmin/isaacsim/GR00T-WholeBodyControl"); os.environ.setdefault("GSIM_SELFCOL", "1")
os.environ.setdefault("FG_STAND_ARM", "0.2,0.65,0.6")
for p in (HERE, FALL, os.path.abspath(os.path.join(HERE, '..', 'trip')), os.path.abspath(os.path.join(HERE, '..', '..'))):
    if p not in sys.path: sys.path.insert(0, p)
import numpy as np
import mujoco
import gsim
import env as E
import loop as L
import hf_lib as H

OBJ_BODY = "held_object"
HAND_BODY = "right_wrist_yaw_link"
OBJ_HALF = (0.04, 0.04, 0.06)          # 8 x 8 x 12 cm, long axis = wrist z (vertical in the carry pose)
OBJ_MASS = 0.3
OBJ_POS = (0.095, 0.0, 0.0)            # centre in the wrist_yaw frame (mid palm / fingers)
CARRY_R = [0.272, 0.091, 0.124, 0.353, -0.125, -0.531, -0.091]    # right arm 22..28 (sp, sr, sy, el, wr, wp, wy); hand ~ (0.21, -0.11, 0.02) in the pelvis frame
OBJ_BIT = 4
HEAD_LOCAL = np.array([0.007, 0.0, 0.375])
MIX = [None]                             # event mix override [(kind, p), ...]
WALK = [0]                               # 1: events start from walking (make_walk_event)
COMFIX = [1]
CARRY = [1]                              # 0: stand arms as in round 3 (no carry pose)
OBJ = [1]                                # 0: build the sim without the object


def build_model_obj(dt=0.005, floor_friction=1.0, self_collision=False):
    spec = mujoco.MjSpec.from_file(gsim.XML)
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            if self_collision:
                g.contype, g.conaffinity, g.condim = 3, 3, 3
            else:
                g.contype, g.conaffinity, g.condim = 2, 1, 3
            g.friction = [0.8, 0.005, 0.0001]
    w = spec.worldbody
    fl = w.add_geom(); fl.name = "trip_floor"; fl.type = mujoco.mjtGeom.mjGEOM_PLANE; fl.size = [0, 0, 0.05]
    fl.contype, fl.conaffinity, fl.condim = 1, 2 | OBJ_BIT, 3
    fl.friction = [floor_friction, 0.005, 0.0001]; fl.rgba = [0.55, 0.6, 0.65, 1]
    shape_rng = np.random.default_rng(0)
    for i in range(E.N_BOX + E.N_BUMP):
        bd = w.add_body(); bd.name = ("trip_box%d" % i) if i < E.N_BOX else ("trip_bump%d" % (i - E.N_BOX))
        bd.mocap = True; bd.pos = E.PARK + np.array([3.0 * i, 0, 0])
        g = bd.add_geom(); g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = E.BOX_HALF if i < E.N_BOX else [*shape_rng.uniform(0.04, 0.10, 2), E.BUMP_HALF_Z]
        g.contype, g.conaffinity, g.condim = 1, 2 | OBJ_BIT, 3
        g.friction = [floor_friction, 0.005, 0.0001]; g.rgba = [0.8, 0.4, 0.2, 1]
    if OBJ[0]:
        ob = w.add_body(); ob.name = OBJ_BODY; ob.pos = [0.0, 0.0, 3.0]
        ob.add_freejoint()
        g = ob.add_geom(); g.name = "held_box"; g.type = mujoco.mjtGeom.mjGEOM_BOX; g.size = list(OBJ_HALF)
        g.mass = OBJ_MASS; g.contype, g.conaffinity, g.condim = OBJ_BIT, 0, 3
        g.friction = [0.8, 0.005, 0.0001]; g.rgba = [0.9, 0.2, 0.2, 1]
        eq = spec.add_equality(); eq.type = mujoco.mjtEq.mjEQ_WELD; eq.objtype = mujoco.mjtObj.mjOBJ_BODY
        eq.name1, eq.name2 = HAND_BODY, OBJ_BODY
        eq.data[:] = [0, 0, 0, *OBJ_POS, 1, 0, 0, 0, 1.0]
        eq.active = False                         # switched on after the object has been placed in the hand (set_object)
    li = w.add_light(); li.pos = [0, 0, 4]; li.dir = [0, 0, -1]; li.diffuse = [0.8, 0.8, 0.8]
    spec.option.timestep = dt
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if self_collision:
        for b1, b2 in gsim._near_pairs():
            ex = spec.add_exclude(); ex.bodyname1, ex.bodyname2 = b1, b2
    m = spec.compile()
    m.vis.global_.offwidth, m.vis.global_.offheight = 640, 480
    return m


E.build_model_ext = build_model_obj      # TripSim.__init__ looks the name up in the env module at call time


def set_object(sim):
    """place the box in the hand (pose from the current kinematics), switch the weld on."""
    m, d = sim.m, sim.d
    if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, OBJ_BODY) < 0:
        return False
    hb = m.body(HAND_BODY).id
    mujoco.mj_kinematics(m, d)
    R = d.xmat[hb].reshape(3, 3)
    pos = d.xpos[hb] + R @ np.array(OBJ_POS)
    quat = np.zeros(4); mujoco.mju_mat2Quat(quat, R.flatten())
    j = int(m.body(OBJ_BODY).jntadr[0])
    qa, da = m.jnt_qposadr[j], m.jnt_dofadr[j]
    d.qpos[qa:qa + 3] = pos; d.qpos[qa + 3:qa + 7] = quat; d.qvel[da:da + 6] = 0
    d.eq_active[:] = 1
    mujoco.mj_forward(m, d)
    return True


class ObjProbe:
    """per-model ids for the object contact count."""
    def __init__(self, sim):
        m = sim.m
        self.ok = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "held_box") >= 0
        if self.ok:
            self.g = m.geom("held_box").id
            self.b = m.body(OBJ_BODY).id
        self.is_world = sim.is_world


def _install():
    if getattr(L.Episode, "_obj_patched", False):
        return
    orig_mon_new = L.Episode.mon_new
    orig_hands = L.Episode.hands

    def mon_new(self):
        mon = orig_mon_new(self)
        pr = ObjProbe(self.sim)
        mon.t_obj = 0.0; mon.n_obj = 0; mon.f_obj = 0.0; mon.t_obj_first = None; mon._pr = pr
        mon.a_head = []; mon._vh = None
        if True:
            os_ = mon.substep; c6 = np.zeros(6); sim = self.sim; t0 = float(sim.d.time)
            bt = sim.torso; res6 = np.zeros(6)
            m_gb = sim.m.geom_bodyid; elb = {sim.m.body(nm).id: nm[0] for nm in ('left_elbow_link', 'right_elbow_link')}
            mon.t_elb = {'l': 0.0, 'r': 0.0}
            def substep(sim_, dtp):
                os_(sim_, dtp)
                d = sim_.d; n = d.ncon
                mujoco.mj_objectVelocity(sim_.m, d, mujoco.mjtObj.mjOBJ_BODY, bt, res6, 0)
                Rt = d.xmat[bt].reshape(3, 3); r = Rt @ HEAD_LOCAL - (d.xipos[bt] - d.xpos[bt])
                vh = res6[3:] + np.cross(res6[:3], r)
                if mon._vh is not None: mon.a_head.append((vh - mon._vh) / dtp)
                mon._vh = vh
                if n:
                    g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
                    fl = mon.geom_floor
                    for gi, gj in ((g1, g2), (g2, g1)):
                        sel = fl[gi] & ~fl[gj]
                        if sel.any():
                            for b in np.unique(m_gb[gj[sel]]):
                                if b in elb: mon.t_elb[elb[b]] += dtp
                if not pr.ok: return
                if n:
                    hit = np.nonzero((d.contact.geom1[:n] == pr.g) | (d.contact.geom2[:n] == pr.g))[0]
                    if len(hit):
                        mon.t_obj += dtp; mon.n_obj += 1
                        if mon.t_obj_first is None: mon.t_obj_first = float(d.time) - t0
                        for i in hit:
                            mujoco.mj_contactForce(sim_.m, d, int(i), c6); mon.f_obj = max(mon.f_obj, abs(float(c6[0])))
            mon.substep = substep
            ot_ = mon.tick; mon.t0 = t0; mon.t_tilt15 = None
            def tick(sim_, tmax, dtc):
                ot_(sim_, tmax, dtc)
                if mon.t_tilt15 is None and sim_.tilt_deg() > 15.0:
                    mon.t_tilt15 = float(sim_.d.time) - t0
            mon.tick = tick
        return mon

    def hands(self, mon):
        h = orig_hands(self, mon)
        if getattr(mon, "a_head", None):
            A = np.linalg.norm(np.array(mon.a_head), axis=1)
            h["a_head"] = round(float(np.convolve(A, np.ones(3) / 3, mode="valid").max() / 9.81), 1) if len(A) >= 3 else 0.0
        if hasattr(mon, "t_elb"):
            h["t_elb_L"] = round(mon.t_elb["l"], 3); h["t_elb_R"] = round(mon.t_elb["r"], 3)
        if hasattr(mon, "t0"):
            ti = self.world.acc.get("t_first_impact")
            h["t_tilt15"] = None if mon.t_tilt15 is None else round(mon.t_tilt15, 3)
            h["t_impact"] = None if ti is None else round(ti - mon.t0, 3)
        if hasattr(mon, "t_obj"):
            h["t_obj"] = round(mon.t_obj, 3); h["f_obj"] = round(mon.f_obj, 1); h["obj_first"] = None if mon.t_obj_first is None else round(mon.t_obj_first, 3)
        return h
    orig_me = L.Episode.make_event

    def make_event(self, kind):
        ev, prog = orig_me(self, kind)
        if "t_dist" not in ev:      # onset of the disturbance relative to the start of the event: push at +0.3 s; trips: the forward impulse in the swing
            ev["t_dist"] = 0.3 if prog is None else round(0.3 + prog.Tsh + 0.2 * prog.Tsw, 3)
        return ev, prog
    L.Episode.make_event = make_event
    L.Episode.mon_new = mon_new
    L.Episode.hands = hands
    L.Episode._obj_patched = True


_install()


import mix_h as M
import multiprocessing as mp


def build_item_obj(seed, i, n):
    """mix_h.build_item with the right arm in the carry pose and the object in the hand (objlib.OBJ[0] == 0: carry pose, no object)."""
    cond, yaw = H.conditions(seed, n, cal=True)[i]
    plans = {"back": L.load_plan(M.ARGS.back), "front": L.load_plan(M.ARGS.front)}
    v = [float(x) for x in os.environ["FG_STAND_ARM"].split(",")] + [0.0, 0.0]
    pl = dict(plans["back"]); qr = np.array(pl["q_ref"], float)
    sp, sr, el, wr, sy = v[:5]
    qr[-1, [15, 16, 17, 18, 19]] = [sp, sr, sy, el, wr]
    if CARRY[0]:
        qr[-1, 22:29] = CARRY_R
    else:
        qr[-1, [22, 23, 24, 25, 26]] = [sp, -sr, -sy, el, -wr]
    pl["q_ref"] = qr; plans["back"] = pl
    ep = L.Episode(cond, yaw, seed * 1000 + i, plans, M.ARGS)
    sm = ep.sim; mm, dd = sm.m, sm.d
    def comp(q):
        dd.qpos[sm.qadr] = q; mujoco.mj_kinematics(mm, dd)
        ms = mm.body_mass[:int(mm.body("held_object").id) if OBJ[0] else mm.nbody]
        ms = np.zeros(mm.nbody) + mm.body_mass
        if OBJ[0]: ms[mm.body(OBJ_BODY).id] = 0.0
        c_ = (ms[:, None] * dd.xipos).sum(0) / ms.sum(); return dd.xmat[sm.pelvis].reshape(3, 3).T @ (c_ - dd.xpos[sm.pelvis])
    q_old = np.array(L.load_plan(M.ARGS.back)["q_ref"][-1], float)
    cb = np.array(pl["com_b"], float); cb[-1] += comp(qr[-1]) - comp(q_old); pl["com_b"] = cb
    from gsim import place_on_feet
    plan = plans["back"]
    mujoco.mj_resetData(mm, dd)
    place_on_feet(mm, dd, sm.qadr, plan["q_ref"][-1]); dd.qpos[2] += 0.002
    mujoco.mj_forward(mm, dd)
    if OBJ[0]:
        set_object(sm)
        # COM of the robot with the box (the Balancer's point com_b) in the pelvis frame: add the 0.3 kg
        ob = mm.body(OBJ_BODY).id
        rb = np.nonzero(mm.body_rootid == 1)[0]                          # the robot (pelvis tree); the box is a separate tree
        c_all = (mm.body_mass[rb, None] * dd.xipos[rb]).sum(0)
        mj_ = mm.body_mass[rb].sum()
        R_ = dd.xmat[sm.pelvis].reshape(3, 3)
        c_no = c_all / mj_
        c_all = c_all + mm.body_mass[ob] * dd.xipos[ob]; mj_ = mj_ + mm.body_mass[ob]
        c_wi = c_all / mj_
        if COMFIX[0]:
            cb = np.array(pl["com_b"], float); cb[-1] += R_.T @ (c_wi - c_no); pl["com_b"] = cb
        plan = pl; plans["back"] = pl
    sm.tgt = sm.q()
    ep.stand = L.C.Stand(plan); ep.stand.start(sm.q(), float(dd.time) - 100.0)
    for _ in range(100):
        t = float(dd.time); q, dq, quat, gyro = ep.meas()
        cmd = ep.stand.step_cmd(t, q, dq, quat, gyro); ep.world.tick(cmd["q"], cmd["kp"], cmd["kd"])
    if not (sm.pelvis_z() > 0.70 and sm.tilt_deg() < 8):
        return None
    kinds, probs = zip(*(MIX[0] or M.ARGS.mix)); probs = np.array(probs) / sum(probs)
    kind = str(ep.rng.choice(kinds, p=probs))
    if WALK[0]:
        import types
        ep.make_event = types.MethodType(make_walk_event, ep)
    for _ in range(50):
        t = float(sm.d.time); q, dq, quat, gyro = ep.meas()
        cmd = ep.stand.step_cmd(t, q, dq, quat, gyro); ep.world.tick(cmd["q"], cmd["kp"], cmd["kd"])
    snap = dict(d0=copy.deepcopy(sm.d), st0=copy.deepcopy(ep.stand), cq0=list(sm.cmd_queue), rng=copy.deepcopy(ep.rng.bit_generator.state))
    return ep, kind, snap, plans["back"]


def obj_state(sim):
    m, d = sim.m, sim.d
    hb = m.body(HAND_BODY).id; ob = m.body(OBJ_BODY).id
    R = d.xmat[hb].reshape(3, 3)
    err = d.xpos[ob] - (d.xpos[hb] + R @ np.array(OBJ_POS))
    return float(np.linalg.norm(err)), float(d.xpos[ob][2])


# ----------------------------------------------------------------------------------------------------------- walking events
WALK_KINDS = [("walk_none", 0.25), ("walk_push", 0.25), ("walk_box", 0.25), ("walk_snag", 0.25)]
WALK_PARAMS = {}                          # overrides of the step parameters (Tsh, Tsw, Tdb, clear, ...)
WALK_PAUSE = 0.4
WALK_STEPS = (3, 6)                       # number of steps, uniform integer in [lo, hi)
WALK_STRIDE = (0.08, 0.14)
WALK_ARC = [0]


class StepSequence:
    """m one-step arc programs (alternating legs, each = the single step of night/trip, parameters of step_params.json) one after the other with a
    pause: the foot goes forward and returns (marching / stepping in place, ~0.9 steps per 2 s); the multi-step forward WalkProgram of ctl.py
    is not stable in this MuJoCo sim (all 5-8 step walks fell without any disturbance). Same interface as WalkProgram for ctl.Stand."""
    def __init__(self, progs, pause):
        self.progs, self.pause = progs, pause
        p0 = progs[0]
        self.ky, self.kvy = p0.ky, p0.kvy
        self.P = p0.T_step + pause
        self.T_total = len(progs) * self.P + 0.4
        self.Tsh, self.Tsw, self.Tdb, self.T_step = p0.Tsh, p0.Tsw, p0.Tdb, self.P

    def _loc(self, ts):
        j = min(max(int(ts // self.P), 0), len(self.progs) - 1)
        return self.progs[j], ts - j * self.P

    def e_shift(self, ts):
        p, lt = self._loc(ts); return p.e_shift(lt)

    def offsets(self, ts):
        p, lt = self._loc(ts); return p.offsets(lt)


def make_walk_event(self, kind):
    """Episode.make_event replacement (bound to the episode): the stand starts a StepSequence (3-5 steps of the scripted stepping) and the
    disturbance hits during one of the steps 1..m-1 (so the stepping is established). Returns (ev, prog) as loop.Episode.make_event."""
    import ctl as C
    import env as E_
    sim, rng, st = self.sim, self.rng, self.stand
    t = float(sim.d.time)
    ev = {"kind": kind}
    plan = st.plan
    key = id(plan)
    if key not in self.iks:
        self.iks[key] = [C.LegIK(plan["q_ref"][-1], 0), C.LegIK(plan["q_ref"][-1], 1)]
    side0 = int(rng.integers(0, 2))
    m_steps = int(rng.integers(*WALK_STEPS))
    progs = []
    for j in range(m_steps):
        kw = dict(L.step_params()); kw.update(WALK_PARAMS)
        kw.update({"stride": float(rng.uniform(*WALK_STRIDE)), "arc": True, "n_steps": 1})
        kw["clear"] = float(rng.uniform(0.09, 0.16))
        progs.append(C.WalkProgram(plan["q_ref"][-1], (side0 + j) % 2, iks=self.iks[key], **kw))
    prog = StepSequence(progs, WALK_PAUSE)
    t0 = t + 0.3
    st.begin_step(t0, prog)
    R = sim.R(); fwd = R[:, 0].copy(); fwd[2] = 0; fwd /= np.linalg.norm(fwd)
    ev.update({"side": "R" if side0 else "L", "n_steps": m_steps})
    effects = []
    k = int(rng.integers(min(1, m_steps - 1), m_steps))
    pk = progs[k]
    t_sw = t0 + k * prog.P + pk.Tsh
    sw = pk.side
    foot = sim.b_foot["right" if sw else "left"]
    if kind == "walk_push":
        t_p = t0 + float(rng.uniform(k * prog.P + 0.3, k * prog.P + pk.Tsh + pk.Tsw + 0.3))
        p = E_.sample_push(rng, t_p, sim)
        effects.append(p); ev.update(p.info); ev["t_dist"] = round(t_p - t, 3)
    elif kind in ("walk_box", "walk_snag"):
        jlo, jhi = L_TRIP_J
        J = float(rng.uniform(jlo, jhi)); ang = float(rng.uniform(-20, 20)); ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        dirw = np.array([ca * fwd[0] - sa * fwd[1], sa * fwd[0] + ca * fwd[1], 0.0]); dur = 0.15
        t_m = t_sw + 0.2 * pk.Tsw
        effects.append(E_.Push(sim.b_pelvis, dirw * (J / dur), t_m, dur)); ev["mom_J"] = round(J, 2); ev["t_dist"] = round(t_m - t, 3)
        ev["step_k"] = k
        if kind == "walk_box":
            h = float(rng.uniform(0.03, 0.08)); dd = float(rng.uniform(0.0, 0.04)); hx = 0.03
            toe = sim.d.xpos[foot] + 0.15 * fwd
            ctr = toe[:2] + (dd + hx) * fwd[:2]
            sim.place_box(0, ctr, math.atan2(fwd[1], fwd[0]), h); ev.update({"box_h": round(h, 3), "box_dist": round(dd, 3)})
        else:
            tt = E_.Tether(foot, t_sw + 0.1 * pk.Tsw, float(rng.uniform(0.3, 0.7)), fmax=float(rng.uniform(120, 250)))
            effects.append(tt); ev.update({"snag_fmax": round(tt.fmax), "snag_dur": round(tt.dur, 2)})
    else:
        ev["t_dist"] = None
    sim.effects = effects
    ev["t_end"] = t0 + prog.T_total + 4.0
    return ev, prog


L_TRIP_J = (6.0, 16.0)
