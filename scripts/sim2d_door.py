"""Click-to-go through a doorway into a room the map has not seen (robot code, 2D sim, see sim2d_click_to_go.py).

    python3 scripts/sim2d_door.py [--runs 20] [--width 0.86]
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


def run(seed, width):
    rng = np.random.default_rng(seed)
    y0, y1 = 5.0 - width / 2, 5.0 + width / 2
    segs = S.box(4.0, 3.0, 8.0, 6.0) + [(3.5, 0.0, 3.5, y0, 2.4), (3.5, y1, 3.5, 6.0, 2.4)]
    start, goal = np.array([rng.uniform(5.5, 7.0), rng.uniform(1.2, 2.5)]), np.array([1.5, rng.uniform(2.5, 4.5)])
    sim = S.Sim(segs, start, rng.uniform(-math.pi, math.pi), rng)
    for _ in range(40):
        sim.t += 0.05
        sim.sense()
        sim.localise()
    try:
        sim.nav.start_goal(sim.nav.plan_goal([tuple(goal)]))
    except ValueError as e:
        return "refused: " + str(e), math.inf
    low = math.inf
    for k in range(int(150 / 0.05)):
        sim.step(k)
        low = min(low, S.clearance(sim.segs, sim.p))
        st = sim.nav.status()
        if low < S.BODY_RADIUS - 0.05:
            return "COLLISION", low
        if st["state"] == "SUCCEEDED" and not st.get("partial"):
            return "reached", low
        if st["goal_stopped"] and not st["goal_stopped"].startswith("waiting"):
            return "stopped: " + st["goal_stopped"], low
    return "timeout", low


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--width", type=float, default=0.86)
    a = ap.parse_args()
    res = [run(i, a.width) for i in range(a.runs)]
    print(f"== door {a.width} m:", dict(Counter(r[0] for r in res)), f"closest {min(r[1] for r in res):.2f} m")
