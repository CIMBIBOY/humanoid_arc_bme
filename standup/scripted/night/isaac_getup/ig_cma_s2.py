"""Stage S2: CMA on sit params (16 = build_sit 15 + waist lean) + knot edits (hip pitch, knee, waist pitch, shoulder pitch, elbow; 6 knots 2.0..9.2 s) of v1, Isaac-scored.
python ig_cma_s2.py OUTDIR GENS "srv0,srv1,srv2" INIT.json|none [seeds comma list]"""
import sys, json, time, os
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4] / "standup/scripted/night/isaac_getup"))
import numpy as np, cma
import plan_lib as P
from ig_client import Pool
OUT = sys.argv[1]; GENS = int(sys.argv[2]); SRV = sys.argv[3].split(","); INIT = sys.argv[4]
SEEDS = [int(s) for s in (sys.argv[5].split(",") if len(sys.argv) > 5 else range(1, 15))]
RUN = (__import__("os").environ["ARC_DATA_DIR"] + "/ig_runs/")
os.makedirs(OUT, exist_ok=True)

LO0 = np.array([1.30, 0.15, -1.7, 0.0, 1.3, 0.2, 0.0, -0.15, -0.5, -0.5, 1.0, 1.6, 2.1, -0.1, 0.2, 0.0])
HI0 = np.array([1.55, 0.45, -0.9, 1.2, 1.9, 0.7, 0.6, 0.15, 0.3, 0.5, 1.5, 1.9, 2.8, 0.4, 0.8, 0.2])
KN = (2.0, 2.6, 3.2, 4.0, 5.2, 6.6, 8.0, 9.2)
JR = {0: ((0, 6), 1.0), 1: ((3, 9), 1.0), 2: ((14,), 1.0), 3: ((15, 22), 1.0), 4: ((18, 25), 1.0)}
NK = len(KN) - 2
LO1 = np.array([-0.5, -0.6, -0.12, -0.8, -0.8]); HI1 = np.array([0.5, 0.6, 0.12, 0.8, 0.8])
LO = np.r_[LO0, np.tile(LO1, NK)]; HI = np.r_[HI0, np.tile(HI1, NK)]
x0 = np.r_[np.r_[P.sit_x0(), 0.0], np.zeros(NK * 5)]
if INIT != "none":
    d = json.load(open(INIT)); xi = np.array(d["x"]); x0[:len(xi)] = xi
x0 = np.clip(x0, LO, HI)

def build_tr(x):
    tr = P.v1_like(x[:15], waist_lean=x[15])
    X = np.asarray(x[16:]).reshape(NK, 5)
    t = P.PE.tvec(tr); q = np.asarray(tr["q_ref"], float).copy()
    for k, (js, sg) in JR.items():
        d = np.interp(t, np.array(KN), np.r_[0, X[:, k], 0])
        for j in js:
            q[:, j] += d
    tr["q_ref"] = np.clip(q, P.PC.JOINT_RANGE[:, 0] + 0.02, P.PC.JOINT_RANGE[:, 1] - 0.02)
    return tr

def trial_score(t):
    tmx = t.get("tilt_max_2.5_9.5", 90.0); tmn = t.get("tilt_mean_2.5_9.5", 90.0)
    if t.get("verdict") not in ("stopped",) or "tilt@8" not in t:
        return 10.0 + 0.05 * tmx + 0.03 * tmn
    bad = (t.get("z@11", 1.0) < 0.2) or (t["tilt@8"] > 35) or (t["z@8"] < 0.115) or (t["tilt@6"] > 45) or t.get("retries", 0) > 0
    return (10.0 if bad else 0.0) + 0.05 * tmx + 0.03 * tmn

STOP_T = float(os.environ.get("STOP_T", "8.6"))
from ig_client import EnvPool
EP = EnvPool()
SRVD = [RUN + s for s in SRV]            # one directory per environment (srv0: house scene spawn, srv1: flat plane, ...): every candidate runs on all of them

def evaluate(xs, tag):
    by = {d: [] for d in SRVD}
    for i, x in enumerate(xs):
        p = f"{OUT}/{tag}_{i}.npz"; P.save(build_tr(x), p)
        for d in SRVD:
            by[d].append(dict(plan=p, layout="layout_scripted_g1_back_v1.yaml", seeds=SEEDS, pose="back", stop_t=STOP_T, hold=0.0))
    R = EP.run(by); out = []
    for i in range(len(xs)):
        sc, trs, bad = [], [], False
        for d in SRVD:
            r = R[d][i]
            if "error" in r:
                bad = True; break
            sc += [trial_score(t) for t in r["trials"]]; trs += r["trials"]
        if bad:
            print("ERR", flush=True); out.append((99.0, 0, [])); continue
        out.append((float(np.mean(sc)), sum(s < 5 for s in sc), trs))
    return out

if __name__ == "__main__":
    (J0, ok0, _), = evaluate([x0], "base")
    print(f"base J {J0:.3f} sit ok {ok0}/{len(SEEDS)}", flush=True)
    sig = np.r_[np.full(16, 0.08), np.full(NK * 5, 0.15)]
    es = cma.CMAEvolutionStrategy((x0 - LO) / (HI - LO), 0.12, dict(popsize=int(os.environ.get("POP", "12")), bounds=[0, 1], seed=int(time.time()) % 1000, verbose=-9))
    best = (J0, x0, ok0)
    for g in range(GENS):
        X = es.ask(); xs = [LO + np.array(x) * (HI - LO) for x in X]
        R = evaluate(xs, f"g{g}"); F = [r[0] for r in R]; es.tell(X, F); i = int(np.argmin(F))
        if F[i] < best[0]: best = (F[i], xs[i], R[i][1])
        print(f"gen {g} min {min(F):.3f} (ok {R[i][1]}/{len(SEEDS)}) best {best[0]:.3f} (ok {best[2]}) {time.strftime('%H:%M:%S')}", flush=True)
        json.dump(dict(J=best[0], ok=best[2], x=best[1].tolist(), seeds=SEEDS), open(f"{OUT}/best.json", "w"))
