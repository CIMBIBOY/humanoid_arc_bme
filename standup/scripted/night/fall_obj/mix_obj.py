"""Eval harness with the held object: python mix_obj.py --seed 501 --n 250 --procs 10 --guards none,../fall/final_spec_v3.json --out r.json [--noobj]
Same events as night/fall/mix_h3.py (stand posture 0.2/0.65/0.6 for the left arm, right arm in the carry pose, box in the right hand). Per fall:
hands-free (floor + body, whole event), object-floor-free (t_obj == 0), both."""
import sys, os, json, time, argparse
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import objlib as O
import numpy as np
import mix_h as M
import mix_h3 as M3

M.build_item = O.build_item_obj          # worker3 resolves M.build_item at call time (fork: the patch is inherited)

def hf(ev): return ev["hands"]["t_floor"] == 0 and ev["hands"]["t_self"] == 0
def of(ev): return ev["hands"].get("t_obj", 0.0) == 0

def summarize_obj(res, base):
    s = M3.summarize3(res, base)
    keys = [k for k in res if "error" not in res[k]]; falls = [k for k in keys if base[k]["fell"]]
    g = [res[k] for k in falls]
    s["hands_free"] = sum(hf(x) for x in g); s["obj_free"] = sum(of(x) for x in g); s["both_free"] = sum(hf(x) and of(x) for x in g)
    s["n_falls"] = len(falls)
    by = {}
    for kd in sorted(set(base[k]["kind"] for k in keys)):
        ks = [k for k in falls if base[k]["kind"] == kd]
        by[kd] = "%d/%d/%d of %d" % (sum(hf(res[k]) for k in ks), sum(of(res[k]) for k in ks), sum(hf(res[k]) and of(res[k]) for k in ks), len(ks))
    s["by_kind_hands/obj/both"] = by
    ah = [x["hands"].get("a_head", 0.0) for x in g]; s["head_g_med_max"] = [round(float(np.median(ah)), 1) if ah else 0, round(float(max(ah)), 1) if ah else 0]
    fo = [x["hands"].get("f_obj", 0.0) for x in g if not of(x)]; s["obj_force_med"] = round(float(np.median(fo)), 0) if fo else 0
    # walking / timing: per kind (all events): n, base falls, guard falls, fired, induced, false alarms; latency of the fire after the disturbance onset
    pk = {}
    for kd in sorted(set(base[k]["kind"] for k in keys)):
        ks = [k for k in keys if base[k]["kind"] == kd]
        pk[kd] = dict(n=len(ks), base_fell=sum(base[k]["fell"] for k in ks), guard_fell=sum(res[k]["fell"] for k in ks), fired=sum(bool(res[k].get("fired")) for k in ks),
                      induced=sum((not base[k]["fell"]) and res[k]["fell"] for k in ks), false_alarm=sum((not base[k]["fell"]) and bool(res[k].get("fired")) for k in ks))
    s["per_kind"] = pk
    lat = [res[k]["t_fire_rel"] - res[k]["t_dist"] for k in falls if res[k].get("t_fire_rel") is not None and res[k].get("t_dist") is not None]
    s["latency_s_med_p90_max_n"] = [round(float(np.median(lat)), 3), round(float(np.percentile(lat, 90)), 3), round(float(max(lat)), 3), len(lat)] if lat else None
    lead = [res[k]["hands"]["t_impact"] - res[k]["t_fire_rel"] for k in falls if res[k].get("t_fire_rel") is not None and res[k]["hands"].get("t_impact") is not None]
    s["lead_before_impact_s_med_min_n"] = [round(float(np.median(lead)), 3), round(float(min(lead)), 3), len(lead)] if lead else None
    s["fire_after_impact"] = sum(1 for x in lead if x < 0)
    lt = [res[k]["t_fire_rel"] - res[k]["hands"]["t_tilt15"] for k in falls if res[k].get("t_fire_rel") is not None and res[k]["hands"].get("t_tilt15") is not None]
    s["fire_vs_tilt15_s_med_max_n"] = [round(float(np.median(lt)), 3), round(float(max(lt)), 3), len(lt)] if lt else None
    s["obj_fail_keys"] = [k for k in falls if not of(res[k])][:40]; s["hand_fail_keys"] = [k for k in falls if not hf(res[k])][:40]
    return s

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=501); ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--guards", default="none"); ap.add_argument("--out", default=None); ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--noobj", action="store_true"); ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--walk", action="store_true", help="events start from stepping (objlib.make_walk_event), flat floor")
    ap.add_argument("--steps", type=int, nargs=2, default=[2, 4]); ap.add_argument("--stdstand", action="store_true", help="no carry pose, no object (the round-3 stand)")
    a = ap.parse_args()
    if a.noobj: O.OBJ[0] = 0
    if a.stdstand: O.OBJ[0] = 0; O.CARRY[0] = 0
    if a.walk:
        O.WALK[0] = 1; O.MIX[0] = O.WALK_KINDS; O.WALK_STEPS = tuple(a.steps); M.ARGS.floor = "fric"
    t0 = time.time()
    Mx = M3.Mix3(a.seed, a.n, a.procs, extra=[tuple(int(v) for v in e.split(":")) for e in a.extra])
    print("built", len(Mx.base), "items", round(time.time() - t0), "s; baseline falls", sum(v["fell"] for v in Mx.base.values()), flush=True)
    out = {"base": Mx.base, "runs": {}}
    for gname in a.guards.split(","):
        spec = None if gname == "none" else json.load(open(gname))
        t1 = time.time(); res = Mx.run(spec); s = summarize_obj(res, Mx.base)
        print("GUARD", gname, round(time.time() - t1), "s", json.dumps(s), flush=True)
        out["runs"][gname] = {"res": res, "summary": s}
        if a.out: json.dump(out, open(a.out, "w"))
    Mx.close()
