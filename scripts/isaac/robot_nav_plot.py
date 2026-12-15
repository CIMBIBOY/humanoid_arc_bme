"""Plot robot_nav_sim.py traces: one panel per trial with the true walked path, the planned routes, the boxes and the goal.

    python3 scripts/isaac/robot_nav_plot.py RUN_trace.jsonl OUT.png
"""

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

runs = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    runs.setdefault((r["route"], r["trial"]), []).append(r)
n = len(runs)
fig, axes = plt.subplots((n + 2) // 3, min(3, n), figsize=(6 * min(3, n), 5 * ((n + 2) // 3)), squeeze=False)
for ax, ((route, trial), rows) in zip(axes.flat, runs.items()):
    seen = []
    for r in rows:
        if r["path"] and r["path"] not in seen:
            seen.append(r["path"])
    for i, p in enumerate(seen):
        ax.plot(*zip(*p), "--", lw=0.8, color=plt.cm.viridis(i / max(1, len(seen) - 1)))
    ax.plot([r["x"] for r in rows], [r["y"] for r in rows], "k", lw=2)
    for r in rows[::40]:
        ax.annotate(f"{r['t']:.0f}", (r["x"], r["y"]), fontsize=7)
    for x, y, w, d, _ in rows[-1]["boxes"]:
        ax.add_patch(Rectangle((x - w / 2, y - d / 2), w, d, color="tab:red", alpha=0.6))
    ax.plot(*rows[0]["goal"], "g*", ms=14)
    ax.plot(rows[0]["x"], rows[0]["y"], "ko")
    ax.set_title(f"{route} {trial}: closest {min(r['clear'] for r in rows):.2f} m, replans {rows[-1]['replans']}")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=100)
