"""Long click-to-go runs with the robot's code: a 18 x 10 m hall, many boxes, boxes appearing on the route while the robot walks.

    python3 scripts/sim2d_long.py [--runs 20] [--seed 0] [--static-boxes 10] [--dropped 3] [--vmax 0.35]

Per run: reached or not, time, mean speed along the walk, share of time standing, closest approach. Same simulator limits as
sim2d_click_to_go.py (no gait, no balance, no localisation drift).
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim2d_click_to_go as S  # noqa: E402

import humanoid_arc_bme.onboard.runtime.path_follow as PF  # noqa: E402


def hall(rng, n_static):
    segs = S.box(8.0, 0.0, 18.0, 10.0)
    start, goal = np.array([0.0, rng.uniform(-3, 3)]), np.array([14.0, rng.uniform(-3, 3)])
    boxes = []
    while len(boxes) < n_static:
        c = rng.uniform([1.5, -4.2], [12.8, 4.2])
        w, d = rng.uniform(0.3, 0.8, 2)
        if min(np.linalg.norm(c - start), np.linalg.norm(c - goal)) > 1.4 and all(np.linalg.norm(c - o) > 1.6 for o in boxes):
            boxes.append(c)
            segs += S.box(c[0], c[1], w, d, rng.uniform(0.5, 1.2))
    return segs, start, goal


def run(seed, n_static, n_drop, verbose=False):
    rng = np.random.default_rng(seed)
    segs, start, goal = hall(rng, n_static)
    sim = S.Sim(segs, start, rng.uniform(-math.pi, math.pi), rng)
    for _ in range(40):
        sim.t += 0.05
        sim.sense()
        sim.localise()
    waypoints = [tuple(goal)]
    try:
        sim.nav.start_goal(sim.nav.plan_goal(waypoints))
    except ValueError:
        # the far goal is not mapped yet: go in two legs, as an operator would
        return {"out": "refused"}
    drop_at = sorted(rng.uniform(1.0, 11.0, n_drop))
    low, standing, walked, k, blocked, last, drops = math.inf, 0, 0.0, 0, 0, sim.p.copy(), 0
    out = "timeout (300 s)"
    for k in range(int(300 / 0.05)):
        res = sim.step(k)
        step = float(np.linalg.norm(sim.p - last))
        last = sim.p.copy()
        walked += step
        standing += step < 0.005
        if drop_at and sim.p[0] > drop_at[0] and k % 10 == 0 and sim.nav.goal_path:
            path = np.asarray(sim.nav.goal_path)
            dense = np.vstack([a + (b - a) * np.linspace(0, 1, 60)[:, None] for a, b in zip(path[:-1], path[1:])])
            ahead = [q for q in dense if 1.5 < np.linalg.norm(q - sim.p) < 2.2 and q[0] > sim.p[0] and np.linalg.norm(q - goal) > 1.2]
            if ahead:
                q = ahead[int(rng.integers(len(ahead)))]
                sim.segs += S.box(q[0], q[1], 0.4, 0.4, 0.9)
                drop_at.pop(0)
                drops += 1
        low = min(low, S.clearance(sim.segs, sim.p))
        st = sim.nav.status()
        if low < S.BODY_RADIUS - 0.05:
            out = "COLLISION"
            break
        if st["state"] == "SUCCEEDED" and not st.get("partial"):
            out = "reached"
            break
        if st["goal_stopped"] and not st["goal_stopped"].startswith("waiting"):
            out = "gave up: " + st["goal_stopped"]
            break
    t = (k + 1) * 0.05
    r = {"out": out, "t": t, "detour": walked / float(np.linalg.norm(goal - start)), "walked": walked, "speed": walked / t, "standing": standing / (k + 1), "low": low,
         "replans": sim.nav.replans, "drops": drops}
    if verbose:
        print(seed, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in r.items()})
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--static-boxes", type=int, default=10)
    ap.add_argument("--dropped", type=int, default=3)
    ap.add_argument("--vmax", type=float, default=None)
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    if a.vmax:
        PF.GOAL_LIMITS["v_fwd_max"] = a.vmax
    res = [run(a.seed + i, a.static_boxes, a.dropped, a.v) for i in range(a.runs)]
    print(f"== {a.runs} runs, {a.static_boxes} boxes + up to {a.dropped} dropped, vmax {PF.GOAL_LIMITS['v_fwd_max']}")
    for name, n in Counter(r["out"] for r in res).most_common():
        print(f"   {n:3d}  {name}")
    done = [r for r in res if "t" in r]
    ok = [r for r in done if r["out"] == "reached"]
    if ok:
        print(f"   reached runs: mean {np.mean([r['t'] for r in ok]):.0f} s, mean speed {np.mean([r['speed'] for r in ok]):.2f} m/s, "
              f"standing {100 * np.mean([r['standing'] for r in ok]):.0f} % of the time, replans {np.mean([r['replans'] for r in ok]):.1f}, "
              f"boxes dropped {np.mean([r['drops'] for r in ok]):.1f}")
    if done:
        print(f"   closest approach {min(r['low'] for r in done):.2f} m (body radius {S.BODY_RADIUS})")
