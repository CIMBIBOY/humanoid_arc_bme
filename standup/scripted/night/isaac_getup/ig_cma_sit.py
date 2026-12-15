"""Stage S: CMA on the sit-up / tuck parameters of v1 (15 build_sit params + waist lean), scored in ISAAC through the ig_sim server pool.
python ig_cma_sit.py OUTDIR GENS "srv0,srv1,srv2" [seeds]   (run with venvs/standup/bin/python: cma, numpy)"""
import sys, json, time, os
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4] / "standup/scripted/night/isaac_getup"))
import numpy as np, cma
import plan_lib as P
from ig_client import Pool
OUT = sys.argv[1]; GENS = int(sys.argv[2]); SRV = sys.argv[3].split(",")
SEEDS = [int(s) for s in (sys.argv[4].split(",") if len(sys.argv) > 4 else range(1, 15))]
RUN = (__import__("os").environ["ARC_DATA_DIR"] + "/ig_runs/")
os.makedirs(OUT, exist_ok=True)
pool = Pool([RUN + s for s in SRV])
LO = np.array([1.30, 0.15, -1.7, 0.0, 1.3, 0.2, 0.0, -0.15, -0.5, -0.5, 1.0, 1.6, 2.1, -0.1, 0.2, 0.0])
HI = np.array([1.55, 0.45, -0.9, 1.2, 1.9, 0.7, 0.6, 0.15, 0.3, 0.5, 1.5, 1.9, 2.8, 0.4, 0.8, 0.2])
x0 = np.r_[P.sit_x0(), 0.0]
x0 = np.clip(x0, LO, HI)

def trial_score(t):
    if t.get("verdict") not in ("stopped",) or "tilt@8" not in t:
        return 10.0 + 0.02 * (90 - min(90, t.get("tilt@4", 90)))
    bad = (t["tilt@8"] > 35) or (t["z@8"] < 0.115) or (t["tilt@6"] > 45) or t.get("retries", 0) > 0
    return (10.0 if bad else 0.0) + 0.03 * t["tilt@8"] + 0.02 * t["tilt@6"] + 0.02 * t["tilt@4"]

def build(x, name):
    tr = P.v1_like(x[:15], waist_lean=x[15])
    p = f"{OUT}/{name}.npz"
    probs = P.save(tr, p)
    return p, probs

def evaluate(xs, tag):
    jobs, meta = [], []
    for i, x in enumerate(xs):
        p, probs = build(x, f"{tag}_{i}")
        jobs.append(dict(plan=p, layout="layout_scripted_g1_back_v1.yaml", seeds=SEEDS, pose="back", stop_t=9.5, hold=0.0))
    R = pool.map(jobs)
    out = []
    for r in R:
        if "error" in r:
            print("ERR", r["error"][-300:], flush=True); out.append((99.0, 0, [])); continue
        sc = [trial_score(t) for t in r["trials"]]
        ok = sum(s < 5 for s in sc)
        out.append((float(np.mean(sc)), ok, r["trials"]))
    return out

if __name__ == "__main__":
    t0 = time.time()
    (J0, ok0, tr0), = evaluate([x0], "base")
    print(f"base J {J0:.3f} sit ok {ok0}/{len(SEEDS)}  ({time.time()-t0:.0f} s)", flush=True)
    es = cma.CMAEvolutionStrategy((x0 - LO) / (HI - LO), 0.15, dict(popsize=12, bounds=[0, 1], seed=int(time.time()) % 1000, verbose=-9))
    best = (J0, x0, ok0)
    for g in range(GENS):
        X = es.ask()
        xs = [LO + np.array(x) * (HI - LO) for x in X]
        R = evaluate(xs, f"g{g}")
        F = [r[0] for r in R]
        es.tell(X, F)
        i = int(np.argmin(F))
        if F[i] < best[0]:
            best = (F[i], xs[i], R[i][1])
        print(f"gen {g} min {min(F):.3f} (ok {R[i][1]}/{len(SEEDS)}) best {best[0]:.3f} (ok {best[2]}) {time.strftime('%H:%M:%S')}", flush=True)
        json.dump(dict(J=best[0], ok=best[2], x=best[1].tolist(), seeds=SEEDS), open(f"{OUT}/best.json", "w"))
