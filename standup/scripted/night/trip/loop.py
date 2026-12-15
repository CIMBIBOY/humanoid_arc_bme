"""Safety loop in a stress environment: stand -> disturbance -> fall (fall reflex) -> lying -> matching get-up -> stand, repeated.

Plug-in points (command line):
  --back  PATH   supine get-up plan (.npz, player_core format); default traj/getup_candA9.npz
  --front PATH   prone get-up plan; default none ("no plan for prone": the cycle is recorded as failed)
  --reflex SPEC  none | damp | PATH/TO/module.py   (module: make_reflex(plan) -> object, or class FallGuard; interface below)
Reflex interface: obj.reset(); obj.step(t, q, dq, quat, gyro, tau=None, q_cmd=None) -> None | dict(q, kp, kd, ...);
  optional obj.disarm() / obj.arm() (called around get-ups), obj.state ('armed' | 'disarmed' | other = fired).
  The loop calls step every 20 ms tick while standing, and while lying after a fire until the get-up starts.

Everything goes through player_core.Player (Stand wraps it): sim and robot run the same logic. Physics: gsim.Sim (MuJoCo, 200 Hz,
calibrated conditions H.conditions(seed, n, cal=True)), self-collision OFF by default as in the plans' design harness (--selfcol: ON), see env.py.
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
SCRIPTED = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SCRIPTED))
import numpy as np  # noqa: E402
import mujoco  # noqa: E402

import env as E  # noqa: E402
import ctl as C  # noqa: E402
import hf_lib as H  # noqa: E402
from gsim import EFF, KP0, KD0  # noqa: E402
from player_core import load_traj, validate  # noqa: E402

DT = 0.02
Z_STAND = 0.70            # pelvis height (m) counted as standing (plan end pose is 0.755 m)
GETUP_HOLD = 3.0
SETTLE_MAX = 6.0

GROUPS = {"torso": ("torso_link", "waist_yaw_link", "waist_roll_link"), "pelvis": ("pelvis",),
          "foot": ("ankle_roll_link",), "arm": ("shoulder", "elbow", "wrist_roll"), "hand": ("wrist_pitch", "wrist_yaw", "hand"),
          "leg": ("hip", "knee", "ankle_pitch")}


# ------------------------------------------------------------------------------------------------------------- reflexes
class NoReflex:
    name = "none"
    state = "armed"

    def reset(self):
        pass

    def step(self, *a, **k):
        return None


class DampReflex:
    """Placeholder: when the tilt exceeds `tilt_fire` deg (or tilt > 12 deg with the lean rate above rate_fire deg/s), go limp
    (kp 0, kd 0.5 x nominal, target = measured q) and stay limp. No attempt at protecting anything."""
    name = "damp"

    def __init__(self, tilt_fire=22.0, rate_fire=60.0):
        self.tilt_fire, self.rate_fire = tilt_fire, rate_fire
        self.reset()

    def reset(self):
        self.state = "armed"
        self.prev = None

    def disarm(self):
        if self.state == "armed":
            self.state = "disarmed"

    def arm(self):
        self.reset()

    def step(self, t, q, dq, quat, gyro, tau=None, q_cmd=None):
        if self.state == "disarmed":
            return None
        from balance import quat_to_rot
        R = quat_to_rot(quat)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))
        rate = 0.0 if self.prev is None else (tilt - self.prev) / DT
        self.prev = tilt
        if self.state == "armed" and (tilt > self.tilt_fire or (tilt > 12.0 and rate > self.rate_fire)):
            self.state = "fired"
        if self.state == "armed":
            return None
        return {"q": np.asarray(q, float).copy(), "kp": np.zeros(29), "kd": 0.5 * KD0, "state": self.state}


def load_reflex(spec, plan):
    if spec in (None, "", "none"):
        return NoReflex()
    if spec == "damp":
        return DampReflex()
    path = Path(spec).resolve()
    sys.path.insert(0, str(path.parent))
    s = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    if hasattr(mod, "make_reflex"):
        r = mod.make_reflex(plan)
    elif hasattr(mod, "FallGuard"):
        kw = {}
        try:
            import inspect
            if "com_b" in inspect.signature(mod.FallGuard.__init__).parameters:
                kw = {"com_b": np.asarray(plan["com_b"][-1]), "e_nom": np.asarray(plan["e_ref"][-1])}
        except Exception:
            pass
        r = mod.FallGuard(**kw)
    else:
        raise ValueError("reflex module has neither make_reflex(plan) nor FallGuard")
    r.name = path.stem
    return r


def reflex_fired(r):
    return getattr(r, "state", "armed") not in ("armed", "disarmed")


# ------------------------------------------------------------------------------------------------------------- world
def body_group(name):
    for g, keys in GROUPS.items():
        if g == "leg" and "ankle_roll" in name:
            continue
        if any(k in name for k in keys):
            if g == "arm" and any(k in name for k in GROUPS["hand"]):
                continue
            return g
    return "other"


class World:
    """sim + monitors + accumulators; one tick() = 20 ms."""

    def __init__(self, sim):
        self.sim = sim
        m = sim.m
        self.grp_of = {b: body_group(m.body(b).name) for b in range(1, m.nbody)}
        self.is_world = sim.is_world
        self.gbody = m.geom_bodyid
        self.acc = None
        self.new_acc()
        self.c6 = np.zeros(6)

    def new_acc(self):
        self.acc = {"imp": {g: 0.0 for g in GROUPS}, "tau_peak": np.zeros(29), "t_sat": 0.0, "t_first_impact": None, "n": 0}
        return self.acc

    def tick(self, q_tgt, kp, kd, mons=(), imp_thresh=20.0):
        sim, d, m = self.sim, self.sim.d, self.sim.m
        sim.gain = np.asarray(kp) / KP0
        sim.dgain = np.asarray(kd) / KD0
        tgt = np.clip(q_tgt, sim.lo, sim.hi)
        dtp = m.opt.timestep
        tmax = np.zeros(29)
        acc = self.acc
        peak = {g: 0.0 for g in GROUPS}
        for k in range(sim.n_sub):
            sim.cmd_queue.append(tgt)
            use = sim.cmd_queue[0] if len(sim.cmd_queue) > sim.delay else sim.cmd_queue[-1]
            if len(sim.cmd_queue) > sim.delay:
                sim.cmd_queue.pop(0)
            sim._pd(use)
            sim.sub_step()
            tmax = np.maximum(tmax, np.abs(sim.tau))
            for mon in mons:
                mon.substep(sim, dtp)
            n = d.ncon
            if n:
                g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
                w1, w2 = self.is_world[g1], self.is_world[g2]
                sel = np.nonzero(w1 ^ w2)[0]
                if len(sel):
                    byb = {}
                    for i in sel:
                        gr = g2[i] if w1[i] else g1[i]
                        b = int(self.gbody[gr])
                        mujoco.mj_contactForce(m, d, int(i), self.c6)
                        byb[b] = byb.get(b, 0.0) + abs(float(self.c6[0]))
                    for b, f in byb.items():
                        g = self.grp_of.get(b, "other")
                        if g in peak and f > peak[g]:
                            peak[g] = f
                        if g not in ("foot", "other") and f > imp_thresh and acc["t_first_impact"] is None:
                            acc["t_first_impact"] = float(d.time)
        for g, f in peak.items():
            acc["imp"][g] = max(acc["imp"][g], f)
        fr = tmax / EFF
        acc["tau_peak"] = np.maximum(acc["tau_peak"], fr)
        acc["t_sat"] += DT * float((fr >= 0.95).any())
        acc["n"] += 1
        for mon in mons:
            mon.tick(sim, tmax, sim.n_sub * dtp)
        sim.tgt = tgt


def classify(R):
    ax, ay = R[2, 0], R[2, 1]
    if R[2, 2] > 0.8:
        return "upright"
    if ax > 0.6:
        return "supine"
    if ax < -0.6:
        return "prone"
    return "side"


def lying_basis(R):
    return "supine" if R[2, 0] >= 0 else "prone"


# ------------------------------------------------------------------------------------------------------------- episode
class Episode:
    def __init__(self, cond, yaw, ep_seed, plans, args):
        self.args = args
        self.plans = plans                      # {"back": plan dict | None, "front": plan dict | None}
        self.rng = np.random.default_rng(ep_seed)
        rand = dict(cond["rand"])
        rand["self_collision"] = bool(args.selfcol)
        self.cond = cond
        self.yaw = yaw
        self.sim = E.TripSim(rand)
        self.world = World(self.sim)
        self.floor = None
        if args.floor != "off":
            sl = 3.0 if args.floor in ("slope", "full") else 0.0
            self.floor = E.sample_floor(self.rng, self.sim, slope_deg=sl, bumps=args.floor in ("bumps", "full"),
                                        fr_on=args.floor != "bumps")
        self.reset_lying()
        self.reflex = load_reflex(args.reflex, plans["back"] or plans["front"])
        self.stand = None
        self.events = []
        self.getups = []
        self.assisted = 0
        self.iks = {}
        self.n_cycles_done = 0

    # ---------------------------------------------------------------- helpers
    def reset_lying(self):
        self.sim.reset_lying(self.rng, joint_noise=self.cond["noise"], yaw=float(self.rng.uniform(-math.pi, math.pi)))

    def meas(self):
        s = self.sim
        return s.q(), s.dq(), s.d.qpos[3:7].copy(), s.gyro()

    def mon_new(self):
        mon = H.Monitor(self.sim, np.ones(29))
        mon.geom_floor = mon.geom_floor | self.sim.is_world      # obstacles / bumps count as floor, not as 'self'
        mon.geom_robot = ~mon.geom_floor
        return mon

    def hands(self, mon):
        return {"t_floor": round(mon.t_floor, 2), "t_self": round(mon.t_self, 2)}

    # ---------------------------------------------------------------- get-up
    def getup(self, plan, name):
        """Run the plan from the current (lying) state until done + hold. Returns result dict; self.stand set on success."""
        sim, w = self.sim, self.world
        st = C.Stand(plan)
        q0, dq0, quat0, gy0 = self.meas()
        t = float(sim.d.time)
        st.start(q0, t)
        mon = self.mon_new()
        w.new_acc()
        if hasattr(self.reflex, "disarm"):
            self.reflex.disarm()
        T = plan["t_end"] * (1 + int(plan.get("retry_max", 0))) + GETUP_HOLD
        n = int(round(T / DT))
        zs, tilts, jvs = [], [], []
        abort = None
        t_done = None
        for i in range(n):
            t = float(sim.d.time)
            q, dq, quat, gyro = self.meas()
            cmd = st.step_cmd(t, q, dq, quat, gyro)
            if cmd["abort"]:
                abort = cmd["abort"]
                break
            w.tick(cmd["q"], cmd["kp"], cmd["kd"], (mon,))
            zs.append(sim.pelvis_z())
            tilts.append(sim.tilt_deg())
            jvs.append(float(np.abs(sim.dq()).max()))
            if cmd["done"] and t_done is None:
                t_done = t
            if t_done is not None and t >= t_done + GETUP_HOLD - 1e-9:
                break
        k3 = int(GETUP_HOLD / DT)
        z, tilt, jv = np.array(zs), np.array(tilts), np.array(jvs)
        ok = bool(abort is None and len(z) >= k3 and t_done is not None and (z[-k3:] >= 0.73).all() and (tilt[-k3:] < 10).all()
                  and jv[-25:].max() < 0.5)
        res = {"plan": name, "ok": ok, "abort": abort, "t": round(len(z) * DT, 1), "z_end": round(float(z[-1]), 3) if len(z) else 0.0,
               "hands": self.hands(mon), "tau_peak": round(float(w.acc["tau_peak"].max()), 2), "t_sat": round(w.acc["t_sat"], 2),
               "imp": {k: round(v) for k, v in w.acc["imp"].items() if k in ("torso", "pelvis")}}
        if abort:    # the runner stops: hold the last pose softly for 1 s and let it settle
            for _ in range(50):
                q, dq, quat, gyro = self.meas()
                w.tick(q, 0.3 * KP0, 0.8 * KD0, (mon,))
        if ok:
            self.stand = st
            self.reflex.reset()          # fresh armed state for the new standing phase
        return res

    # ---------------------------------------------------------------- disturbance + fall
    def make_event(self, kind):
        sim, rng = self.sim, self.rng
        t = float(sim.d.time)
        st = self.stand
        ev = {"kind": kind}
        if kind == "push":
            p = E.sample_push(rng, t + 0.3, sim, j_range=self.args.push_j, ang_deg=getattr(self, "push_ang", None))
            sim.effects = [p]
            ev.update(p.info)
            ev["t_end"] = t + 0.3 + p.dur + self.args.watch
            return ev, None
        # trip: scripted slow stepping (planar IK + balancer, parameters tuned by tune_step.py) with a forward momentum impulse at
        # the start of the swing (a walking body carries momentum; this robot has no walking controller) and then an obstacle in
        # front of the swing foot (trip_box), a snagged foot (trip_snag) or nothing (trip_none = control for the same motion).
        plan = st.plan
        key = id(plan)
        if key not in self.iks:
            self.iks[key] = [C.LegIK(plan["q_ref"][-1], 0), C.LegIK(plan["q_ref"][-1], 1)]
        side = int(rng.integers(0, 2))
        stride = float(rng.uniform(0.08, 0.14))
        kw = dict(step_params())
        kw.update({"stride": stride, "arc": True, "n_steps": 1})
        kw["clear"] = float(rng.uniform(0.09, 0.16))      # commanded lift; the stance sag takes ~3-4 cm of it
        prog = C.WalkProgram(plan["q_ref"][-1], side, iks=self.iks[key], **kw)
        t0 = t + 0.3
        st.begin_step(t0, prog)
        R = sim.R()
        fwd = R[:, 0].copy()
        fwd[2] = 0
        fwd /= np.linalg.norm(fwd)
        ev.update({"side": "R" if side else "L", "stride": round(stride, 3)})
        effects = []
        jlo, jhi = self.args.trip_j
        if jhi > 0:
            J = float(rng.uniform(jlo, jhi))
            ang = float(rng.uniform(-20, 20))
            dirw = np.array([math.cos(math.radians(ang)) * fwd[0] - math.sin(math.radians(ang)) * fwd[1],
                             math.sin(math.radians(ang)) * fwd[0] + math.cos(math.radians(ang)) * fwd[1], 0.0])
            dur = 0.15
            mom = E.Push(sim.b_pelvis, dirw * (J / dur), t0 + prog.Tsh + 0.2 * prog.Tsw, dur)
            effects.append(mom)
            ev["mom_J"] = round(J, 2)
        foot = sim.b_foot["right" if side else "left"]
        if kind == "trip_box":
            h = float(rng.uniform(0.03, 0.08))
            d = float(rng.uniform(0.0, 0.04))
            toe = sim.d.xpos[foot] + 0.15 * fwd
            hx = 0.03
            ctr = toe[:2] + (d + hx) * fwd[:2]
            yaw = math.atan2(fwd[1], fwd[0])
            sim.place_box(0, ctr, yaw, h)
            ev.update({"box_h": round(h, 3), "box_dist": round(d, 3)})
        elif kind == "trip_snag":   # tether on the first swing foot, active from the start of the lift
            tt = E.Tether(foot, t0 + prog.Tsh + 0.1 * prog.Tsw, float(rng.uniform(0.3, 0.7)), fmax=float(rng.uniform(120, 250)))
            effects.append(tt)
            ev.update({"snag_fmax": round(tt.fmax), "snag_dur": round(tt.dur, 2)})
        sim.effects = effects
        ev["t_end"] = t0 + prog.T_total + self.args.watch
        return ev, prog

    def disturb_fixed_dir(self, kind, ang_deg):
        self.push_ang = ang_deg
        try:
            return self.disturb(kind)
        finally:
            self.push_ang = None

    def disturb(self, kind):
        """Disturbance event; with a reflex and --counterfactual the same event (same state, same random draws) is first run
        with the reflex disabled, to tell reflex-saved falls from reflex-induced ones."""
        if not self.args.counterfactual or isinstance(self.reflex, NoReflex):
            return self._disturb(kind)
        import copy
        sim = self.sim
        d0, st0, cq0 = copy.deepcopy(sim.d), copy.deepcopy(self.stand), list(sim.cmd_queue)
        rng_state = copy.deepcopy(self.rng.bit_generator.state)
        real, self.reflex = self.reflex, NoReflex()
        try:
            ev_cf = self._disturb(kind)
        finally:
            self.reflex = real
        mujoco.mj_copyData(sim.d, sim.m, d0)
        self.stand, sim.cmd_queue = st0, cq0
        sim.effects = []
        self.rng.bit_generator.state = rng_state
        real.reset()
        ev = self._disturb(kind)
        ev["fell_cf"] = bool(ev_cf["fell"])
        ev["pose_cf"] = ev_cf["pose"]
        return ev

    def _disturb(self, kind):
        """Stand + disturbance window. Returns event dict (with fall / protection outcome); leaves the robot standing or lying settled."""
        sim, w, st, rf = self.sim, self.world, self.stand, self.reflex
        ev, prog = self.make_event(kind)
        mon = self.mon_new()
        w.new_acc()
        t_fire = None
        t_fall = None
        fell = False
        first_tilt = None
        t_start = float(sim.d.time)
        while float(sim.d.time) < ev["t_end"]:
            t = float(sim.d.time)
            q, dq, quat, gyro = self.meas()
            cmd = st.step_cmd(t, q, dq, quat, gyro)
            out = rf.step(t, q, dq, quat, gyro, None, cmd["q"])
            if out is not None and t_fire is None and reflex_fired(rf):
                t_fire = t
            use = out if out is not None else cmd
            w.tick(use["q"], use["kp"], use["kd"], (mon,))
            tilt, z = sim.tilt_deg(), sim.pelvis_z()
            if t_fall is None and (tilt > 35.0 or z < 0.5):
                t_fall = float(sim.d.time)
            if t_fall is not None and float(sim.d.time) - t_fall > 0.3:
                fell = True
                break
        st.stop_step()
        sim.effects = []
        if prog is not None:
            sim.park_box(0)
        # outcome of the window when nothing fell: standing check
        if not fell:
            z, tilt = sim.pelvis_z(), sim.tilt_deg()
            fell = not (z >= Z_STAND and tilt < 15)
            if fell and t_fall is None:
                t_fall = float(sim.d.time)
        ev["fell"] = bool(fell)
        ev["fired"] = bool(t_fire is not None)
        ev["t_fire_rel"] = None if t_fire is None else round(t_fire - t_start, 2)
        ev["false_alarm"] = bool(t_fire is not None and not fell)
        if fell:
            # settle: reflex (if fired) or the standing controller keep running until the robot is at rest
            quiet = 0
            t_s = float(sim.d.time)
            while float(sim.d.time) - t_s < SETTLE_MAX:
                t = float(sim.d.time)
                q, dq, quat, gyro = self.meas()
                cmd = st.step_cmd(t, q, dq, quat, gyro)
                out = rf.step(t, q, dq, quat, gyro, None, cmd["q"])
                if out is not None and t_fire is None and reflex_fired(rf):
                    t_fire = t
                use = out if out is not None else cmd
                w.tick(use["q"], use["kp"], use["kd"], (mon,))
                if np.abs(sim.dq()).max() < 0.3 and np.abs(sim.gyro()).max() < 0.3 and sim.pelvis_z() < 0.45:
                    quiet += 1
                else:
                    quiet = 0
                if quiet >= 50:
                    break
            ti = w.acc["t_first_impact"]
            ev["protected"] = bool(t_fire is not None and (ti is None or t_fire < ti))
            ev["fired"] = bool(t_fire is not None)
            ev["t_fire_rel"] = None if t_fire is None else round(t_fire - t_start, 2)
            ev["pose"] = classify(sim.R())
            ev["z_lying"] = round(sim.pelvis_z(), 2)
        else:
            ev["protected"] = False
            ev["pose"] = "upright"
            if reflex_fired(rf):
                rf.reset()               # false alarm: hand control back to the standing controller
        ev["hands"] = self.hands(mon)
        ev["min_clear"] = round(mon.min_clear, 3)
        ev["imp_N"] = {k: round(v) for k, v in w.acc["imp"].items()}
        ev["tau_peak"] = round(float(w.acc["tau_peak"].max()), 2)
        ev["t_sat"] = round(w.acc["t_sat"], 2)
        return ev

    # ---------------------------------------------------------------- cycle logic
    def recover(self, ev):
        """After a fall: pick the plan for the lying pose and run it (up to max_tries); record. Returns True if standing."""
        args = self.args
        for tries in range(args.max_tries):
            R = self.sim.R()
            pose = classify(R)
            basis = lying_basis(R)
            use = basis if pose != "supine" and pose != "prone" else pose
            plan = self.plans["back"] if use == "supine" else self.plans["front"]
            rec = {"pose": pose, "use": use, "try": tries + 1}
            if plan is None:
                rec.update({"ok": False, "noplan": True, "msg": "no plan for %s" % use})
                self.getups.append(rec)
                ev.setdefault("getup", []).append(rec)
                return False
            res = self.getup(plan, use)
            rec.update(res)
            self.getups.append(rec)
            ev.setdefault("getup", []).append(rec)
            if res["ok"]:
                return True
        return False

    def run(self):
        args, rng = self.args, self.rng
        # initial: lying supine -> back plan
        ev0 = {"kind": "initial"}
        ok = self.recover(ev0)
        self.initial = ev0
        kinds, probs = zip(*args.mix)
        probs = np.array(probs) / sum(probs)
        guard = 0
        while self.n_cycles_done < args.cycles and guard < 4 * args.cycles + 4:
            guard += 1
            if not ok:     # not standing: assisted reset to supine (flagged), then get up again
                if args.assist == "reset" and self.assisted < args.max_assists:
                    self.assisted += 1
                    self.reset_lying()
                    ev0 = {"kind": "assisted_reset"}
                    ok = self.recover(ev0)
                    self.events.append(ev0)
                    continue
                break
            kind = str(rng.choice(kinds, p=probs))
            # hold a second before the next disturbance
            for _ in range(50):
                t = float(self.sim.d.time)
                q, dq, quat, gyro = self.meas()
                cmd = self.stand.step_cmd(t, q, dq, quat, gyro)
                self.world.tick(cmd["q"], cmd["kp"], cmd["kd"])
            ev = self.disturb(kind)
            self.n_cycles_done += 1
            if ev["fell"]:
                ok = self.recover(ev)
                ev["recovered"] = bool(ok)
            else:
                ok = True
            self.events.append(ev)
        return self.summary()

    def summary(self):
        evs = self.events
        falls = [e for e in evs if e.get("kind") not in ("assisted_reset",) and e.get("fell")]
        s = {"cycles": self.n_cycles_done, "falls": len(falls), "protected": sum(1 for e in falls if e.get("protected")),
             "assisted_resets": self.assisted, "floor": self.floor, "initial_ok": bool(self.initial.get("getup", [{}])[-1].get("ok")),
             "events": evs, "initial": self.initial}
        return s


_STEP = None


def step_params():
    global _STEP
    if _STEP is None:
        d = {"dy": 0.085, "Tsh": 0.5, "Tsw": 0.55, "Tdb": 0.35, "clear": 0.09, "k_abd": 1.0, "k_fx": 0.0, "ky": 5.0, "kvy": 1.0}
        f = HERE / "step_params.json"
        if f.exists():
            d.update(json.loads(f.read_text())["params"])
        _STEP = d
    return _STEP


# ------------------------------------------------------------------------------------------------------------- driver
def parse_mix(s):
    out = []
    for kv in s.split(","):
        k, v = kv.split(":")
        out.append((k, float(v)))
    return out


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--back", default=str(SCRIPTED / "traj/getup_candA9.npz"))
    ap.add_argument("--front", default="")
    ap.add_argument("--reflex", default="damp")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--mix", type=parse_mix, default=parse_mix("push:0.5,trip_box:0.3,trip_snag:0.2"))
    ap.add_argument("--floor", default="full", choices=("off", "fric", "slope", "bumps", "full"))
    ap.add_argument("--push-j", type=float, nargs=2, default=None, metavar=("JLO", "JHI"))
    ap.add_argument("--trip-j", type=float, nargs=2, default=(6.0, 16.0), metavar=("JLO", "JHI"),
                    help="forward momentum impulse (N*s) injected at the start of the swing in the trip events (0 0 = none)")
    ap.add_argument("--watch", type=float, default=4.0)
    ap.add_argument("--max-tries", type=int, default=2)
    ap.add_argument("--assist", default="reset", choices=("reset", "stop"))
    ap.add_argument("--max-assists", type=int, default=8, help="teleports to supine per episode after a failed/impossible get-up")
    ap.add_argument("--no-counterfactual", dest="counterfactual", action="store_false", help="skip the run without reflex")
    ap.add_argument("--selfcol", action="store_true", help="robot self-collision on (stricter; the plans were designed with it off)")
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--out", default=str(HERE / "baseline.json"))
    return ap.parse_args(argv)


def load_plan(path):
    if not path:
        return None
    pl = load_traj(path)
    pr = validate(pl, need_envelope=True)
    if pr:
        raise ValueError("%s: %s" % (path, pr))
    return pl


def run_one(task):
    idx, cond, yaw, ep_seed, argd = task
    args = argparse.Namespace(**argd)
    plans = {"back": load_plan(args.back), "front": load_plan(args.front)}
    t0 = time.time()
    try:
        ep = Episode(cond, yaw, ep_seed, plans, args)
        r = ep.run()
    except Exception as e:  # keep the batch going; the failure is part of the record
        import traceback
        r = {"error": repr(e), "trace": traceback.format_exc()[-600:], "cycles": 0, "falls": 0, "protected": 0, "events": [],
             "assisted_resets": 0, "initial_ok": False}
    r["idx"] = idx
    r["wall_s"] = round(time.time() - t0, 1)
    return r


def aggregate(R, args):
    ev = [e for r in R for e in r["events"] if e.get("kind") not in ("assisted_reset",)]
    byk = {}
    for e in ev:
        k = e["kind"]
        d = byk.setdefault(k, {"n": 0, "fell": 0, "protected": 0, "fired": 0, "false_alarm": 0})
        d["n"] += 1
        d["fell"] += int(e.get("fell", False))
        d["protected"] += int(e.get("protected", False))
        d["fired"] += int(e.get("fired", False))
        d["false_alarm"] += int(e.get("false_alarm", False))
    falls = [e for e in ev if e.get("fell")]
    poses = {}
    for e in falls:
        poses[e["pose"]] = poses.get(e["pose"], 0) + 1
    gu = [g for r in R for e in (r["events"] + [r.get("initial", {})]) for g in e.get("getup", [])]
    gu_by = {}
    for g in gu:
        d = gu_by.setdefault(g["pose"], {"attempts": 0, "ok": 0, "noplan": 0})
        d["attempts"] += 1
        d["ok"] += int(g.get("ok", False))
        d["noplan"] += int(g.get("noplan", False))
    # per cycle outcome: a fall followed by standing again
    rec = [e for e in falls if e.get("recovered")]
    imp = {}
    for g in ("torso", "pelvis", "hand", "leg", "arm"):
        v = [e["imp_N"][g] for e in falls if "imp_N" in e]
        imp[g] = {"median": float(np.median(v)) if v else 0.0, "max": float(max(v)) if v else 0.0}
    hand_fall = [e["hands"] for e in falls if "hands" in e]
    unfinished = sum(1 for r in R if r["cycles"] < args.cycles)
    hand_up = [g["hands"] for g in gu if "hands" in g]
    tp_up = [g["tau_peak"] for g in gu if "tau_peak" in g]
    tp_fall = [e["tau_peak"] for e in ev if "tau_peak" in e]
    cf = [e for e in ev if "fell_cf" in e]
    cfs = {"events": len(cf), "fell_without_reflex": sum(e["fell_cf"] for e in cf), "fell_with_reflex": sum(e["fell"] for e in cf),
           "saved": sum(1 for e in cf if e["fell_cf"] and not e["fell"]), "induced": sum(1 for e in cf if not e["fell_cf"] and e["fell"])}
    agg = {
        "counterfactual": cfs,
        "episodes": len(R), "errors": sum(1 for r in R if "error" in r), "cycles": sum(r["cycles"] for r in R),
        "events": len(ev), "by_kind": byk, "falls": len(falls), "protected_falls": sum(int(e.get("protected", False)) for e in falls),
        "fall_poses": poses, "false_alarms": sum(int(e.get("false_alarm", False)) for e in ev),
        "recovered_falls": len(rec), "assisted_resets": sum(r["assisted_resets"] for r in R),
        "getup_by_pose": gu_by,
        "initial_getup_ok": sum(int(r.get("initial_ok", False)) for r in R),
        "complete_cycles": len(rec) + sum(1 for e in ev if not e.get("fell")),
        "hand_contacts_fall_phase": {"events_with_floor": sum(1 for h in hand_fall if h["t_floor"] > 0),
                                     "events_with_self": sum(1 for h in hand_fall if h["t_self"] > 0), "n": len(hand_fall)},
        "hand_contacts_getup_phase": {"attempts_with_floor": sum(1 for h in hand_up if h["t_floor"] > 0),
                                      "attempts_with_self": sum(1 for h in hand_up if h["t_self"] > 0), "n": len(hand_up)},
        "impacts_N_falls": imp,
        "tau_peak_over_EFF": {"fall_phase_max": max(tp_fall) if tp_fall else 0.0, "getup_phase_max": max(tp_up) if tp_up else 0.0,
                              "fall_phase_events_over_0.95": sum(1 for v in tp_fall if v >= 0.95),
                              "getup_attempts_over_0.95": sum(1 for v in tp_up if v >= 0.95)},
        "no_plan": sum(1 for g in gu if g.get("noplan")),
        "episodes_unfinished": unfinished,
        "hand_seconds": {"fall_floor_med": float(np.median([h["t_floor"] for h in hand_fall] or [0])),
                         "fall_self_med": float(np.median([h["t_self"] for h in hand_fall] or [0])),
                         "getup_floor_med": float(np.median([h["t_floor"] for h in hand_up] or [0])),
                         "getup_self_med": float(np.median([h["t_self"] for h in hand_up] or [0]))},
    }
    return agg


def table(agg, args):
    L = ["| metric | value |", "|---|---|"]
    L.append("| episodes x cycles | %d x %d (events %d) |" % (agg["episodes"], args.cycles, agg["events"]))
    for k, d in agg["by_kind"].items():
        L.append("| %s: n / fell / reflex fired / protected | %d / %d / %d / %d |" % (k, d["n"], d["fell"], d["fired"], d["protected"]))
    L.append("| falls (protected) | %d (%d) |" % (agg["falls"], agg["protected_falls"]))
    L.append("| false alarms (reflex fired, no fall) | %d |" % agg["false_alarms"])
    L.append("| fall poses | %s |" % agg["fall_poses"])
    c = agg["counterfactual"]
    if c["events"]:
        L.append("| same events without reflex: falls / with reflex falls / saved / induced | %d / %d / %d / %d (of %d) |"
                 % (c["fell_without_reflex"], c["fell_with_reflex"], c["saved"], c["induced"], c["events"]))
    for p, d in agg["getup_by_pose"].items():
        L.append("| get-up %s: ok / attempts (no plan) | %d / %d (%d) |" % (p, d["ok"], d["attempts"], d["noplan"]))
    L.append("| falls followed by a successful get-up | %d / %d |" % (agg["recovered_falls"], agg["falls"]))
    L.append("| complete cycles (no fall, or fall + get-up) | %d / %d |" % (agg["complete_cycles"], agg["events"]))
    L.append("| assisted resets (teleport to supine) / episodes ended early | %d / %d |" % (agg["assisted_resets"], agg["episodes_unfinished"]))
    hs = agg["hand_seconds"]
    L.append("| median hand seconds floor/self: fall phase; get-up phase | %.2f/%.2f; %.2f/%.2f |" % (hs["fall_floor_med"], hs["fall_self_med"], hs["getup_floor_med"], hs["getup_self_med"]))
    h = agg["hand_contacts_fall_phase"]
    L.append("| hand floor / self contact, fall phase (falling events) | %d / %d of %d |" % (h["events_with_floor"], h["events_with_self"], h["n"]))
    h = agg["hand_contacts_getup_phase"]
    L.append("| hand floor / self contact, get-up phase (attempts) | %d / %d of %d |" % (h["attempts_with_floor"], h["attempts_with_self"], h["n"]))
    for g, v in agg["impacts_N_falls"].items():
        L.append("| impact peak %s, falls (median / max N) | %.0f / %.0f |" % (g, v["median"], v["max"]))
    t = agg["tau_peak_over_EFF"]
    L.append("| peak |tau|/EFF: fall phase / get-up phase | %.2f / %.2f |" % (t["fall_phase_max"], t["getup_phase_max"]))
    L.append("| events / attempts with |tau| >= 0.95 EFF | %d / %d |" % (t["fall_phase_events_over_0.95"], t["getup_attempts_over_0.95"]))
    return "\n".join(L)


def main():
    args = get_args()
    conds = H.conditions(args.seed, args.episodes, cal=True)
    argd = vars(args)
    tasks = [(i, c, y, args.seed * 1000 + i, argd) for i, (c, y) in enumerate(conds)]
    t0 = time.time()
    if args.procs > 1:
        from multiprocessing import Pool
        with Pool(min(args.procs, 3)) as p:
            R = p.map(run_one, tasks, chunksize=1)
    else:
        R = [run_one(t) for t in tasks]
    agg = aggregate(R, args)
    out = {"args": {k: (v if not isinstance(v, list) else v) for k, v in argd.items()}, "aggregate": agg, "episodes": R,
           "wall_s": round(time.time() - t0, 1)}
    Path(args.out).write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    tab = table(agg, args)
    Path(args.out).with_suffix(".md").write_text(tab + "\n")
    print(tab)
    print("wall %.0f s, json %s" % (time.time() - t0, args.out))


if __name__ == "__main__":
    main()
