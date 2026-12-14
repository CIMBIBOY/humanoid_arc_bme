"""Roll stage (face-down): CMA on the 70 roll parameters of night/front/cma_roll.py (3 pose keys x 21 joints + timings), scored in Isaac on the prone start.
J per trial = 6*(gx_end+1) (gx = gravity along body x at the end of the roll: +1 face down, -1 on the back) + 10 if precheck/fault + 0.3 * hand-floor/self seconds (capped 6).
python ig_cma_roll.py OUTDIR GENS "srv0,srv1" INIT.json [seeds] [BASE.npz]   (needs GR00T_WBC_DIR for the model of the MuJoCo-side plan helpers)"""
import sys, json, time, os
sys.path.insert(0, "/home/satiadmin/isaacsim/wt_night_front/standup/scripted/night/isaac_getup")
S = "/home/satiadmin/isaacsim/wt_night_front/standup/scripted"
sys.path[:0] = [S, S + "/night/front"]
os.environ.setdefault("GR00T_WBC_DIR", "/home/satiadmin/isaacsim/GR00T-WholeBodyControl")
import numpy as np, cma
import cma_roll as R, hf_front_plan as FP
from ig_client import EnvPool
import plan_lib as P
OUT, GENS, SRV, INIT = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(","), sys.argv[4]
SEEDS = [int(s) for s in (sys.argv[5].split(",") if len(sys.argv) > 5 and sys.argv[5] != "-" else range(1, 9))]
BASE = sys.argv[6] if len(sys.argv) > 6 else S + "/traj/getup_back_v1.npz"
RUN = "/media/satiadmin/data0/humanoid_arc_data/ig_runs/"; os.makedirs(OUT, exist_ok=True)
LAYOUT = RUN + "layouts/front_roll.yaml"
W_H = float(os.environ.get("W_H", "0.3")); HCAP = 6.0
LO, HI = R.LO, R.HI

def build(x):
    keys = R.keys_from(x)
    return FP.plan_roll([(t, q, g, "roll", False) for (t, q, g) in keys], base=BASE, extras=True)

def trial_score(t):
    h = min(HCAP, float(t.get("hand_floor", {}).get("t", 0.0)) + float(t.get("hand_self", {}).get("t", 0.0)))
    gm = t.get("gx_min", 1.0) if t.get("gx_min") is not None else 1.0
    base = 6 * (t.get("gx_end", 1.0) + 1) + 4 * (gm + 1) + W_H * h          # gx_min: how far it turned at any time (gradient while gx_end is still +1)
    return base if (t.get("verdict") == "stopped" and "gx_end" in t) else 10.0 + base

FREE = [int(k) for k in os.environ.get("FREE", "0,1,2").split(",")]     # which of the 3 pose keys are free (timings always free)
NPJ = len(R.NAMES)
MASK = np.zeros(len(LO), bool)
for k in FREE:
    MASK[k * NPJ:(k + 1) * NPJ] = True
MASK[3 * NPJ:] = True
EP = EnvPool(); SRVD = [RUN + s for s in SRV]

def evaluate(xs, tag):
    by = {d: [] for d in SRVD}
    for i, x in enumerate(xs):
        tr = build(x); p = f"{OUT}/{tag}_{i}.npz"
        PE = P.PE; PE.save(tr, p)
        stop = float(tr["N1"]) * 0.02 + 0.6
        for d in SRVD:
            by[d].append(dict(plan=p, layout=LAYOUT, seeds=SEEDS, pose="front", stop_t=stop, hold=0.0))
    Rr = EP.run(by); out = []
    for i in range(len(xs)):
        sc, trs, bad = [], [], False
        for d in SRVD:
            r = Rr[d][i]
            if "error" in r:
                bad = True; break
            sc += [trial_score(t) for t in r["trials"]]; trs += r["trials"]
        if bad:
            print("ERR", flush=True); out.append((99.0, 0, [])); continue
        out.append((float(np.mean(sc)), sum(s < 2.0 for s in sc), trs))
    return out

if __name__ == "__main__":
    x0 = np.clip(np.array(json.load(open(INIT))["x"]), LO, HI)
    XF = x0.copy()
    full = lambda u: np.where(MASK, u, XF)
    (J0, ok0, _), = evaluate([x0], "base")
    print(f"base J {J0:.3f} supine ok {ok0}/{len(SEEDS) * len(SRVD)}", flush=True)
    es = cma.CMAEvolutionStrategy((x0 - LO) / (HI - LO), float(os.environ.get("SIG", "0.08")), dict(popsize=int(os.environ.get("POP", "14")), bounds=[0, 1], seed=int(time.time()) % 1000, verbose=-9, fixed_variables={int(i): float(((x0 - LO) / (HI - LO))[i]) for i in np.where(~MASK)[0]}))
    best = (J0, x0, ok0)
    for g in range(GENS):
        X = es.ask(); xs = [LO + np.array(x) * (HI - LO) for x in X]
        Rr = evaluate(xs, f"g{g}"); F = [r[0] for r in Rr]; es.tell(X, F); i = int(np.argmin(F))
        if F[i] < best[0]: best = (F[i], xs[i], Rr[i][1])
        print(f"gen {g} min {F[i]:.3f} (ok {Rr[i][1]}) best {best[0]:.3f} (ok {best[2]}) {time.strftime('%H:%M:%S')}", flush=True)
        json.dump(dict(J=best[0], ok=best[2], x=best[1].tolist(), seeds=SEEDS), open(f"{OUT}/best.json", "w"))
