"""Round 3 mix harness: mix_h.py + (a) standard stand arm posture 0.2,0.65,0.6 (FG_STAND_ARM default), (b) signed-distance clearance hinge of the hand
geoms per control tick (fg_clear.ClearMon), (c) opt-in finger curl (guard out['hand_q'] -> fg_hand), (d) a summary per kind / direction class.
  python mix_h3.py eval --seed 501 --n 250 --procs 8 --guards none,final_spec_v2.json,spec3.json --out x.json
"""
import sys, os, json, copy, math, time, argparse
sys.dont_write_bytecode = True
os.environ.setdefault("FG_STAND_ARM", "0.2,0.65,0.6")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mix_h as M
import fg_clear, fg_hand
import numpy as np
import fall_guard as FG
import loop as L

def make_guard3(spec, plan):
    g = FG.FallGuard(cfg=spec.get("cfg"), poses=spec.get("poses"), com_b=np.asarray(plan["com_b"][-1]), e_nom=np.asarray(plan["e_ref"][-1]))
    return fg_hand.HandGuard(g) if g.cfg.get("hand_curl", 0.0) > 0 else g

def run_event3(item, spec):
    ep, kind, snap, plan = item
    import mujoco
    fg_hand.install(); fg_hand.HAND[0] = None
    mujoco.mj_copyData(ep.sim.d, ep.sim.m, snap["d0"])
    ep.stand = copy.deepcopy(snap["st0"]); ep.sim.cmd_queue = list(snap["cq0"]); ep.sim.effects = []
    ep.rng.bit_generator.state = copy.deepcopy(snap["rng"])
    ep.reflex = L.NoReflex() if spec is None else make_guard3(spec, plan)
    if spec is not None: ep.reflex.reset()
    holder = {}
    orig = L.Episode.mon_new
    def mn():
        mon = orig(ep); holder["m"] = mon; holder["t0"] = float(ep.sim.d.time); ot = mon.tick
        cm = fg_clear.ClearMon(ep.sim); holder["c"] = cm
        def tk(*a, **k):
            ot(*a, **k)
            fired = getattr(ep.reflex, "state", "armed") not in ("armed", "disarmed")
            if holder.get("pre") is None and fired:
                holder["pre"] = (mon.t_floor, mon.t_self)
            if holder.get("first") is None and mon.t_floor + mon.t_self > 0:
                holder["first"] = float(ep.sim.d.time) - holder["t0"]; holder["fk"] = "floor" if mon.t_floor > 0 else "self"
            cm.tick(fired)
        mon.tick = tk
        return mon
    ep.mon_new = mn
    ev = ep._disturb(kind)
    fg_hand.HAND[0] = None
    ev["t_first_hand"] = holder.get("first"); ev["first_kind"] = holder.get("fk")
    pre = holder.get("pre"); h = ev["hands"]
    mo = holder["m"]; ev["hands_post"] = {"t_floor": round(max(0.0, mo.t_floor - pre[0]), 3), "t_self": round(max(0.0, mo.t_self - pre[1]), 3)} if pre else dict(h)
    ev["gdir"] = getattr(ep.reflex, "direction", None); ev["gpose"] = getattr(ep.reflex, "pose", None); ev["gstate"] = getattr(ep.reflex, "state", None)
    ev["gnext"] = getattr(ep.reflex, "next_getup", None)
    ev["pairs"] = dict(sorted(mo.self_pairs.items(), key=lambda x: -x[1])[:3])
    ev["clear"] = holder["c"].summary()
    return ev

M.run_event = run_event3

def worker3(conn, jobs, n, drop_nonfalls):
    """as mix_h.worker; with drop_nonfalls the items whose baseline did not fall are freed after the baseline run (memory: ~200 MB per item)."""
    items = {}; base = {}
    for (seed, i, nn) in jobs:
        try:
            it = M.build_item(seed, i, nn)
        except Exception as e:
            it = None
        if it is not None:
            base[(seed, i)] = run_event3(it, None)
            if base[(seed, i)]["fell"] or not drop_nonfalls:
                items[(seed, i)] = it
    conn.send({"ready": True, "base": {f"{k[0]}_{k[1]}": v for k, v in base.items()}})
    while True:
        msg = conn.recv()
        if msg is None: break
        spec, keys = msg
        out = {}
        for k, it in items.items():
            ks = f"{k[0]}_{k[1]}"
            if keys is not None and ks not in keys: continue
            try:
                out[ks] = run_event3(it, spec)
            except Exception as e:
                out[ks] = {"error": repr(e)}
        conn.send(out)

class Mix3(M.Mix):
    def __init__(self, seed, n, nproc=5, extra=(), drop_nonfalls=False):
        import multiprocessing as mp
        self.seed, self.n = seed, n
        idx = [(seed, i, n) for i in range(n)]
        for (s2, n2) in extra: idx = idx + [(s2, i, n2) for i in range(n2)]
        self.procs, self.conns = [], []
        for w in range(nproc):
            a, b = mp.Pipe()
            p = mp.Process(target=worker3, args=(b, idx[w::nproc], n, drop_nonfalls)); p.start()
            self.procs.append(p); self.conns.append(a)
        self.base = {}
        for c in self.conns:
            self.base.update(c.recv()["base"])

def whole_free(ev): return ev["hands"]["t_floor"] == 0 and ev["hands"]["t_self"] == 0

def summarize3(res, base):
    s = M.summarize(res, base)
    keys = [k for k in res if "error" not in res[k]]
    falls = [k for k in keys if base[k]["fell"]]
    # fall set of the GUARD run may differ; metrics over baseline-fall items (as before)
    s["clear_h_total_sum"] = round(sum(res[k]["clear"]["h_total"] for k in falls), 4)
    s["clear_h_total_mean"] = round(s["clear_h_total_sum"] / max(1, len(falls)), 5)
    s["clear_free_ticks"] = sum(1 for k in falls if res[k]["clear"]["h_total"] == 0)
    s["clear_dmin_med"] = round(float(np.median([res[k]["clear"]["dmin"] for k in falls] or [0])), 4)
    s["whole_free_by_kind"] = {}
    for kd in ("push", "trip_box", "trip_snag"):
        ks = [k for k in falls if base[k]["kind"] == kd]
        s["whole_free_by_kind"][kd] = "%d/%d" % (sum(whole_free(res[k]) for k in ks), len(ks))
    s["induced_keys"] = [k for k in keys if not base[k]["fell"] and res[k]["fell"]]
    s["false_alarm_keys"] = [k for k in keys if not base[k]["fell"] and res[k].get("fired")]
    return s

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=501); ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--guards", default="none"); ap.add_argument("--out", default=None); ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()
    t0 = time.time()
    Mx = Mix3(a.seed, a.n, a.procs, extra=[tuple(int(v) for v in e.split(":")) for e in a.extra])
    print("built", len(Mx.base), "items", round(time.time() - t0), "s; baseline falls", sum(v["fell"] for v in Mx.base.values()), flush=True)
    out = {"base": Mx.base, "runs": {}}
    for gname in a.guards.split(","):
        spec = None if gname == "none" else json.load(open(gname))
        t1 = time.time()
        res = Mx.run(spec)
        s = summarize3(res, Mx.base)
        print("GUARD", gname, round(time.time() - t1), "s", json.dumps(s), flush=True)
        out["runs"][gname] = {"res": res, "summary": s}
    if a.out: json.dump(out, open(a.out, "w"))
    Mx.close()
