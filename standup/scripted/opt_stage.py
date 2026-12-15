"""CMA-ES over the keyframes of one stage of the get-up, evaluated in MuJoCo under randomised conditions.

python opt_stage.py --stage squat --gens 60 --pop 16 --conds 6 --workers 2 --out runs/squat1
The prefix (earlier stages) is fixed; its end states are computed once per condition and the stage is played from there.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "pydeps"))
import stages  # noqa: E402
from gsim import Sim, EFF  # noqa: E402
from traj import play  # noqa: E402

G_ST = {}


def sample_cond(rng, nominal=False):
    if nominal:
        return {"rand": {}, "seed": 0, "noise": 0.0}
    lo_frac = float(os.environ.get("OPT_LOWFRIC_FRAC", "0"))   # share of conditions with friction 0.3-0.6 (robustness runs)
    # the extra draw only when lo_frac > 0, so the default random stream (and the seed-7/11 test sets) stay unchanged
    fr = float(rng.uniform(0.3, 0.6)) if (lo_frac > 0 and rng.uniform() < lo_frac) else float(rng.uniform(0.3, 1.5))
    return {"rand": {"friction": fr, "dmass": float(rng.uniform(-1, 3)),
                     "kp_scale": rng.uniform(0.8, 1.2, 29).tolist(), "kd_scale": rng.uniform(0.8, 1.2, 29).tolist(),
                     "delay_steps": int(rng.integers(0, 3))},
            "seed": int(rng.integers(1 << 30)), "noise": 0.15}


def make_start(cond, stage):
    sim = Sim(cond["rand"])
    rng = np.random.default_rng(cond["seed"])
    sim.reset_lying(rng, joint_noise=cond["noise"], yaw=0.0)
    keys, t0 = stage.prefix()
    q_start = sim.q()
    if t0 > 0:
        play(sim, keys, 0.0, t0, q_start=q_start)
    return sim, q_start


def evaluate(args):
    x, stage_name, conds = args
    stage = stages.STAGES[stage_name]
    costs, infos = [], []
    if getattr(stage, "FULL", False):  # whole get-up through the deployed player
        from evaluate import episode
        from make_traj import traj_dict
        from traj import sym_pose
        tr = traj_dict(stage.full_keys(x), stage.BAL, sym_pose(stages.LIE), ff=getattr(stage, "FF", False))
        for cond in conds:
            res, _ = episode(tr, cond, stage.HOLD, yaw=0.0, log_all=True)
            c, info = stage.full_cost(res)
            costs.append(c)
            infos.append(info)
        costs = np.array(costs)
        return float(costs.mean()), infos
    for ci, cond in enumerate(conds):
        sim, q_start = make_start(cond, stage)
        prefix, t0 = stage.prefix()
        keys = prefix + stage.keys_from_x(x, t0)
        log = {}
        play(sim, keys, t0, keys[-1][0] + stage.HOLD, q_start=q_start, log=log)
        c, info = stage.cost(sim, log, t0)
        costs.append(c)
        infos.append(info)
    costs = np.array(costs)
    return float(costs.mean() + 0.5 * costs.max()), infos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--gens", type=int, default=60)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--conds", type=int, default=6)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--x0", help="json file with a start vector (default: the stage's seed)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resample", action="store_true", help="new random conditions every generation; writes mean.json")
    a = ap.parse_args()
    import cma
    stage = stages.STAGES[a.stage]
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    conds = [sample_cond(rng, nominal=True)] + [sample_cond(rng) for _ in range(a.conds - 1)]
    x0 = np.array(json.load(open(a.x0))["x"]) if a.x0 else stage.seed_x()
    lo, hi = stage.bounds()
    # optimise in normalised coordinates u in [0,1]
    span = hi - lo
    u0 = np.clip((x0 - lo) / span, 0.001, 0.999)
    es = cma.CMAEvolutionStrategy(u0, a.sigma, {"bounds": [0, 1], "popsize": a.pop, "seed": a.seed + 1, "verbose": -9})
    pool = Pool(a.workers)
    best = (1e9, None, None)
    f0, info0 = evaluate((x0, a.stage, conds))
    print(json.dumps({"gen": -1, "seed_cost": f0, "info": info0[0]}), flush=True)
    best = (f0, x0, info0)
    json.dump({"x": x0.tolist(), "cost": f0, "infos": info0, "stage": a.stage, "conds": conds, "gen": -1}, open(f"{a.out}/best.json", "w"))
    t_start = time.time()
    for g in range(a.gens):
        if a.resample:  # fresh random conditions every generation (against over-fitting to a fixed set)
            conds = [sample_cond(rng) for _ in range(a.conds)]
        us = es.ask()
        xs = [lo + np.asarray(u) * span for u in us]
        res = pool.map(evaluate, [(x, a.stage, conds) for x in xs])
        fs = [r[0] for r in res]
        es.tell(us, fs)
        k = int(np.argmin(fs))
        if fs[k] < best[0]:
            best = (fs[k], xs[k], res[k][1])
            json.dump({"x": best[1].tolist(), "cost": best[0], "infos": best[2], "stage": a.stage, "conds": conds, "gen": g},
                      open(f"{a.out}/best.json", "w"))
        if a.resample:  # with noisy costs the distribution mean is the estimate to keep
            xm = lo + np.asarray(es.mean) * span
            json.dump({"x": xm.tolist(), "gen": g, "stage": a.stage, "pop_mean_cost": float(np.mean(fs)),
                       "pop_ok_frac": float(np.mean([np.mean([i.get("ok", False) for i in r[1]]) for r in res]))},
                      open(f"{a.out}/mean.json", "w"))
        print(json.dumps({"gen": g, "min": round(min(fs), 3), "median": round(float(np.median(fs)), 3), "best": round(best[0], 3),
                          "sigma": round(es.sigma, 4), "t": round(time.time() - t_start), "best_info0": best[2][0]}), flush=True)
    print("done", best[0])


if __name__ == "__main__":
    main()
