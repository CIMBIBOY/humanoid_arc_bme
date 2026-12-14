"""Mix harness (round 2): falls as the trip loop produces them (stand after a real get-up on the loop's floor/conditions, random mix
push(pelvis|torso) 0.5 / trip_box 0.3 / trip_snag 0.2), replayed with any guard spec. night/trip files are only imported (read only).
Each worker process builds its own episodes once (get-up to stand + snapshot just before the event) and then evaluates guard specs on them.
  python mix_h.py build --seed 301 --n 100 --out mix_train.json     # baseline (no reflex) outcome per item
  python mix_h.py eval  --seed 401 --n 120 --guard spec.json|none --out x.json
"""
import sys, os, json, copy, math, time, argparse
sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("GR00T_WBC_DIR", "/home/satiadmin/isaacsim/GR00T-WholeBodyControl"); os.environ.setdefault("GSIM_SELFCOL", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
TRIP = os.path.abspath(os.path.join(HERE, '..', 'trip'))
sys.path.insert(0, TRIP); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
import numpy as np
import loop as L
import hf_lib as H
import fall_guard as FG
import multiprocessing as mp

ARGS = L.get_args(["--selfcol", "--no-counterfactual", "--reflex", "none"])

def make_guard(spec, plan):
    spec = spec or {}
    return FG.FallGuard(cfg=spec.get("cfg"), poses=spec.get("poses"), com_b=np.asarray(plan["com_b"][-1]), e_nom=np.asarray(plan["e_ref"][-1]))

def build_item(seed, i, n):
    cond, yaw = H.conditions(seed, n, cal=True)[i]
    plans = {"back": L.load_plan(ARGS.back), "front": L.load_plan(ARGS.front)}
    if os.environ.get("FG_STAND_ARM"):        # opt-in stand-pose variant: "sp,sr,el[,wr[,sy]]" for the two arms (right = mirror); the plan file is not touched
        v = [float(x) for x in os.environ["FG_STAND_ARM"].split(",")] + [0.0, 0.0]
        pl = dict(plans["back"]); qr = np.array(pl["q_ref"], float)
        sp, sr, el, wr, sy = v[:5]
        qr[-1, [15, 16, 17, 18, 19]] = [sp, sr, sy, el, wr]; qr[-1, [22, 23, 24, 25, 26]] = [sp, -sr, -sy, el, -wr]
        pl["q_ref"] = qr; plans["back"] = pl
    ep = L.Episode(cond, yaw, seed * 1000 + i, plans, ARGS)
    if os.environ.get("FG_STAND_ARM") and not os.environ.get("FG_NO_COMFIX"):
        # the balancer's COM point (com_b, pelvis frame) must follow the arm mass: shift by the MuJoCo COM change between the plan pose and the variant
        import mujoco
        sm = ep.sim; mm, dd = sm.m, sm.d
        def comp(q):
            dd.qpos[sm.qadr] = q; mujoco.mj_kinematics(mm, dd)
            ms = mm.body_mass; c_ = (ms[:, None] * dd.xipos).sum(0) / ms.sum(); return dd.xmat[sm.pelvis].reshape(3, 3).T @ (c_ - dd.xpos[sm.pelvis])
        q_old = np.array(L.load_plan(ARGS.back)["q_ref"][-1], float)
        delta = comp(qr[-1]) - comp(q_old)
        cb = np.array(pl["com_b"], float); cb[-1] += delta; pl["com_b"] = cb
    # standing start: placed on the feet at the plan's last row and held by the plan's balancer for 2 s (the real get-up fails in most
    # episodes of the loop with self-collision on; this keeps the loop's floor / friction / conditions / events)
    import mujoco
    from gsim import place_on_feet
    plan = plans["back"]
    sim = ep.sim; m, d = sim.m, sim.d
    mujoco.mj_resetData(m, d)
    place_on_feet(m, d, sim.qadr, plan["q_ref"][-1]); d.qpos[2] += 0.002
    mujoco.mj_forward(m, d)
    sim.tgt = sim.q()
    ep.stand = L.C.Stand(plan); ep.stand.start(sim.q(), float(d.time) - 100.0)
    for _ in range(100):
        t = float(d.time); q, dq, quat, gyro = ep.meas()
        cmd = ep.stand.step_cmd(t, q, dq, quat, gyro); ep.world.tick(cmd["q"], cmd["kp"], cmd["kd"])
    if not (sim.pelvis_z() > 0.70 and sim.tilt_deg() < 8):
        return None
    kinds, probs = zip(*ARGS.mix); probs = np.array(probs) / sum(probs)
    kind = str(ep.rng.choice(kinds, p=probs))
    for _ in range(50):
        t = float(ep.sim.d.time); q, dq, quat, gyro = ep.meas()
        cmd = ep.stand.step_cmd(t, q, dq, quat, gyro); ep.world.tick(cmd["q"], cmd["kp"], cmd["kd"])
    snap = dict(d0=copy.deepcopy(ep.sim.d), st0=copy.deepcopy(ep.stand), cq0=list(ep.sim.cmd_queue), rng=copy.deepcopy(ep.rng.bit_generator.state))
    return ep, kind, snap, plans["back"]

def run_event(item, spec):
    ep, kind, snap, plan = item
    import mujoco
    mujoco.mj_copyData(ep.sim.d, ep.sim.m, snap["d0"])
    ep.stand = copy.deepcopy(snap["st0"]); ep.sim.cmd_queue = list(snap["cq0"]); ep.sim.effects = []
    ep.rng.bit_generator.state = copy.deepcopy(snap["rng"])
    ep.reflex = L.NoReflex() if spec is None else make_guard(spec, plan)
    if spec is not None: ep.reflex.reset()
    holder = {}
    orig = L.Episode.mon_new
    def mn():
        mon = orig(ep); holder["m"] = mon; holder["t0"] = float(ep.sim.d.time); ot = mon.tick
        def tk(*a, **k):
            ot(*a, **k)
            if holder.get("pre") is None and getattr(ep.reflex, "state", "armed") not in ("armed", "disarmed"):
                holder["pre"] = (mon.t_floor, mon.t_self)
            if holder.get("first") is None and mon.t_floor + mon.t_self > 0:
                holder["first"] = float(ep.sim.d.time) - holder["t0"]; holder["fk"] = "floor" if mon.t_floor > 0 else "self"
        mon.tick = tk
        return mon
    ep.mon_new = mn
    ev = ep._disturb(kind)
    ev["t_first_hand"] = holder.get("first"); ev["first_kind"] = holder.get("fk")
    pre = holder.get("pre"); h = ev["hands"]
    mo = holder["m"]; ev["hands_post"] = {"t_floor": round(max(0.0, mo.t_floor - pre[0]), 3), "t_self": round(max(0.0, mo.t_self - pre[1]), 3)} if pre else dict(h)
    ev["gdir"] = getattr(ep.reflex, "direction", None); ev["gpose"] = getattr(ep.reflex, "pose", None); ev["gstate"] = getattr(ep.reflex, "state", None)
    ev["gnext"] = getattr(ep.reflex, "next_getup", None)
    ev["pairs"] = dict(sorted(holder["m"].self_pairs.items(), key=lambda x: -x[1])[:3]) if "m" in holder else {}
    return ev

def worker(conn, jobs, n):
    items = {}
    for (seed, i, nn) in jobs:
        try:
            it = build_item(seed, i, nn)
        except Exception as e:
            it = None
        if it is not None:
            items[(seed, i)] = it
    base = {}
    for k, it in items.items():
        base[k] = run_event(it, None)
    conn.send({"ready": True, "base": {f"{k[0]}_{k[1]}": v for k, v in base.items()}})
    while True:
        msg = conn.recv()
        if msg is None: break
        spec, keys = msg   # keys: list of "seed_i" or None for all
        out = {}
        for k, it in items.items():
            ks = f"{k[0]}_{k[1]}"
            if keys is not None and ks not in keys: continue
            try:
                out[ks] = run_event(it, spec)
            except Exception as e:
                out[ks] = {"error": repr(e)}
        conn.send(out)

class Mix:
    def __init__(self, seed, n, nproc=5, subset=None, extra=()):
        self.seed, self.n = seed, n
        idx = [(seed, i, n) for i in range(n)] if subset is None else subset
        for (s2, n2) in extra: idx = idx + [(s2, i, n2) for i in range(n2)]
        self.procs, self.conns = [], []
        for w in range(nproc):
            a, b = mp.Pipe()
            p = mp.Process(target=worker, args=(b, idx[w::nproc], n)); p.start()
            self.procs.append(p); self.conns.append(a)
        self.base = {}
        for c in self.conns:
            self.base.update(c.recv()["base"])
    def run(self, spec, keys=None):
        for c in self.conns: c.send((spec, keys))
        out = {}
        for c in self.conns: out.update(c.recv())
        return out
    def close(self):
        for c in self.conns: c.send(None)
        for p in self.procs: p.join(timeout=20)
        for p in self.procs:
            if p.is_alive(): p.terminate()

def hand_free(ev): return ev["hands"]["t_floor"] == 0 and ev["hands"]["t_self"] == 0
def hand_free_post(ev):
    h = ev.get("hands_post", ev["hands"]); return h["t_floor"] <= 0.0 and h["t_self"] <= 0.0

def summarize(res, base, only_falls=True):
    keys = [k for k in res if "error" not in res[k]]
    falls = [k for k in keys if base[k]["fell"]]
    g = [res[k] for k in falls]; b = [base[k] for k in falls]
    def med(L_, f): 
        v = [f(x) for x in L_]; return (float(np.median(v)), float(np.max(v))) if v else (0, 0)
    nonf = [k for k in keys if not base[k]["fell"]]
    s = dict(n_items=len(keys), n_fall_base=len(falls),
             fell_guard=sum(res[k]["fell"] for k in falls), induced=sum(1 for k in nonf if res[k]["fell"]), false_alarm=sum(1 for k in nonf if res[k].get("fired")),
             n_nonfall=len(nonf), fired_on_falls=sum(1 for x in g if x["fired"]),
             hand_free_post_guard=sum(hand_free_post(x) for x in g), hand_free_base=sum(hand_free(x) for x in b), hand_free_guard=sum(hand_free(x) for x in g),
             t_hand_le05_guard=sum(1 for x in g if x["hands"]["t_floor"] + x["hands"]["t_self"] <= 0.05),
             floor_base=sum(1 for x in b if x["hands"]["t_floor"] > 0), floor_guard=sum(1 for x in g if x["hands"]["t_floor"] > 0),
             self_base=sum(1 for x in b if x["hands"]["t_self"] > 0), self_guard=sum(1 for x in g if x["hands"]["t_self"] > 0),
             torso_base=med(b, lambda x: x["imp_N"]["torso"]), torso_guard=med(g, lambda x: x["imp_N"]["torso"]),
             pelvis_base=med(b, lambda x: x["imp_N"]["pelvis"]), pelvis_guard=med(g, lambda x: x["imp_N"]["pelvis"]),
             arm_base=med(b, lambda x: x["imp_N"]["arm"]), arm_guard=med(g, lambda x: x["imp_N"]["arm"]),
             hand_N_base=med(b, lambda x: x["imp_N"]["hand"]), hand_N_guard=med(g, lambda x: x["imp_N"]["hand"]),
             poses_guard={p: sum(1 for x in g if x["pose"] == p) for p in sorted(set(x["pose"] for x in g))},
             poses_base={p: sum(1 for x in b if x["pose"] == p) for p in sorted(set(x["pose"] for x in b))},
             kinds={k_: sum(1 for k in falls if base[k]["kind"] == k_) for k_ in ("push", "trip_box", "trip_snag")})
    return s

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--seed", type=int, default=301); ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--guard", default="none"); ap.add_argument("--out", default=None); ap.add_argument("--procs", type=int, default=5)
    a = ap.parse_args()
    t0 = time.time()
    M = Mix(a.seed, a.n, a.procs)
    print("built", len(M.base), "items", round(time.time() - t0), "s", flush=True)
    if a.mode == "build":
        json.dump(M.base, open(a.out, "w"))
        nf = sum(1 for v in M.base.values() if v["fell"]); print("baseline falls", nf, "of", len(M.base))
    else:
        spec = None if a.guard == "none" else (json.load(open(a.guard)) if a.guard != "defaults" else {})
        res = M.run(spec)
        s = summarize(res, M.base)
        nf = [k for k in M.base]
        s["all_events_base"] = dict(n=len(nf), fell=sum(M.base[k]["fell"] for k in nf), hand_contact_events=sum(1 for k in nf if M.base[k]["hands"]["t_floor"] + M.base[k]["hands"]["t_self"] > 0),
                                    nonfall_hand_contact=sum(1 for k in nf if not M.base[k]["fell"] and M.base[k]["hands"]["t_self"] > 0)); print(json.dumps(s))
        if a.out: json.dump({"res": res, "base": M.base, "summary": s}, open(a.out, "w"))
    M.close()
