"""How much of the disturbance distribution can the standing balancer (Player at the end of the plan) survive?
Standing snapshots from a get-up of the back plan; pushes on a grid of impulses x directions, and the stepping trips with/without
obstacle / snag. No reflex (the balancer alone). Output: JSON + table."""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import loop as L  # noqa: E402
import hf_lib as H  # noqa: E402

JS = [2, 5, 8, 11, 14, 17, 20, 25, 30]
NDIR = 8


def snapshot(ep):
    return copy.deepcopy(ep.sim.d), copy.deepcopy(ep.stand), list(ep.sim.cmd_queue)


def restore(ep, snap):
    d0, st0, cq = snap
    mujoco.mj_copyData(ep.sim.d, ep.sim.m, d0)
    ep.stand = copy.deepcopy(st0)
    ep.sim.cmd_queue = list(cq)
    ep.sim.effects = []
    ep.world.new_acc()


def work(task):
    ci, cond, yaw, argd = task
    import argparse as ap
    a = ap.Namespace(**argd)
    a.skip_push = argd.get('skip_push', False)
    plans = {"back": L.load_plan(a.back), "front": None}
    ep = L.Episode(cond, yaw, 1000 + ci, plans, a)
    ev0 = {}
    ok = ep.recover(ev0)
    if not ok:
        return {"ci": ci, "ok": False}
    snap = snapshot(ep)
    rng = np.random.default_rng(ci)
    out = {"ci": ci, "ok": True, "push": [], "trip": []}
    for J in (JS if not a.skip_push else []):
        for k in range(NDIR):
            restore(ep, snap)
            ep.args.push_j = (J, J)
            # direction on the grid (heading frame), applied through the rng draw order of sample_push: set angle explicitly
            ep.rng = np.random.default_rng(int(rng.integers(1 << 30)))
            e = ep.disturb_fixed_dir("push", 360.0 * (k + rng.uniform()) / NDIR - 180.0)
            out["push"].append({"J": J, "ang": e["ang_deg"], "where": e["where"], "fell": e["fell"], "pose": e["pose"]})
    for kind in ("trip_none", "trip_box", "trip_snag"):
        for rep in range(a.trip_reps):
            restore(ep, snap)
            ep.rng = np.random.default_rng(int(rng.integers(1 << 30)))
            e = ep.disturb(kind)
            out["trip"].append({"kind": kind, "fell": e["fell"], "pose": e["pose"], **{k: v for k, v in e.items() if k in ("box_h", "box_dist", "stride", "side", "snag_fmax")}})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--trip-reps", type=int, default=6)
    ap.add_argument("--skip-push", action="store_true")
    ap.add_argument("--floor", default="off")
    ap.add_argument("--trip-j", type=float, nargs=2, default=(6.0, 16.0))
    ap.add_argument("--out", default=str(HERE / "survival.json"))
    ap.add_argument("--back", default=str(L.SCRIPTED / "traj/getup_candA9.npz"))
    a = ap.parse_args()
    base = L.get_args(["--reflex", "none", "--floor", a.floor, "--back", a.back, "--trip-j", str(a.trip_j[0]), str(a.trip_j[1])])
    base.trip_reps = a.trip_reps
    base.skip_push = a.skip_push
    argd = vars(base)
    conds = H.conditions(a.seed, a.n, cal=True)
    tasks = [(i, c, y, argd) for i, (c, y) in enumerate(conds)]
    t0 = time.time()
    from multiprocessing import Pool
    with Pool(a.procs) as p:
        R = p.map(work, tasks, chunksize=1)
    ok = [r for r in R if r["ok"]]
    L_ = ["| impulse N*s | dv m/s | n | survived |", "|---|---|---|---|"]
    for J in JS:
        ev = [e for r in ok for e in r["push"] if e["J"] == J]
        L_.append("| %d | %.2f | %d | %.0f %% |" % (J, J / 36.2, len(ev), 100 * np.mean([not e["fell"] for e in ev])))
    L_.append("")
    for w in ("pelvis", "torso"):
        ev = [e for r in ok for e in r["push"] if e["where"] == w]
        if ev:
            L_.append("push at %s: survived %.0f %% of %d (all J in %d..%d)" % (w, 100 * np.mean([not e["fell"] for e in ev]), len(ev), JS[0], JS[-1]))
    allp = [e for r in ok for e in r["push"]]
    fl = [e for e in allp if e["fell"]]
    def sector(a):
        a = (a + 180) % 360 - 180
        return "front" if abs(a) < 45 else ("back" if abs(a) > 135 else "side")
    L_.append("")
    L_.append("| push direction (heading frame) | falls | prone | supine | side |")
    L_.append("|---|---|---|---|---|")
    for sc in ("front", "side", "back"):
        f = [e for e in fl if sector(e["ang"]) == sc]
        L_.append("| %s | %d | %d | %d | %d |" % (sc, len(f), sum(e["pose"] == "prone" for e in f), sum(e["pose"] == "supine" for e in f), sum(e["pose"] == "side" for e in f)))
    # uniform J in 2..30 (what loop.py draws): weight the grid cells by the interval each represents
    wts = {J: (JS[min(i + 1, len(JS) - 1)] - JS[max(i - 1, 0)]) / 2 for i, J in enumerate(JS)}
    num = sum(wts[e["J"]] * (not e["fell"]) for e in allp)
    den = sum(wts[e["J"]] for e in allp)
    if den:
        L_.append("survival fraction under the loop's uniform J in 2..30: %.0f %%" % (100 * num / den))
    L_.append("")
    L_.append("| trip kind | n | fell |")
    L_.append("|---|---|---|")
    for kind in ("trip_none", "trip_box", "trip_snag"):
        ev = [e for r in ok for e in r["trip"] if e["kind"] == kind]
        L_.append("| %s | %d | %d (%.0f %%) |" % (kind, len(ev), sum(e["fell"] for e in ev), 100 * np.mean([e["fell"] for e in ev])))
    ev = [e for r in ok for e in r["trip"] if e["kind"] == "trip_box"]
    for lo, hi in ((0.03, 0.05), (0.05, 0.08)):
        s = [e for e in ev if lo <= e["box_h"] < hi]
        if s:
            L_.append("trip_box h %.0f-%.0f cm: fell %d of %d" % (lo * 100, hi * 100, sum(e["fell"] for e in s), len(s)))
    txt = "\n".join(L_)
    print("conditions with a standing start: %d of %d, wall %.0f s" % (len(ok), len(R), time.time() - t0))
    print(txt)
    Path(a.out).write_text(json.dumps({"R": R, "table": txt}, indent=1, default=str))
    Path(a.out).with_suffix(".md").write_text(txt + "\n")


if __name__ == "__main__":
    main()
