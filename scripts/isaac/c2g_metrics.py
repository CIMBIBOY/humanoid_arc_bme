"""Pure-python metrics of the click-to-go harness (c2g_sim.py): no Kit, no numpy, unit-testable (tests/test_c2g_metrics.py).

Cross-track (2026-11-28 nav review): the old number measured EVERY trace point against the LAST plan, so a replan that starts somewhere else
(n3#2: replan polyline starting at (5.87, 2.11), start pose (4.99, 0.79)) reported the distance of the START POSE from a plan that did not
exist yet ('1.613 m'). Now each point is measured against the plan that was ACTIVE at its time; the same trace against plan 0 (the plan the
operator confirmed) and against the last plan are reported separately.
"""
from __future__ import annotations

import math


def seg_dist(p, a, b) -> float:
    """Distance from point p to the segment a-b (2D)."""
    ax, ay, bx, by = a[0], a[1], b[0], b[1]
    L2 = (bx - ax) ** 2 + (by - ay) ** 2 or 1e-9
    u = max(0.0, min(1.0, ((p[0] - ax) * (bx - ax) + (p[1] - ay) * (by - ay)) / L2))
    return math.hypot(p[0] - ax - u * (bx - ax), p[1] - ay - u * (by - ay))


def path_dist(p, path):
    """Distance from p to the polyline `path` (>= 2 points), else None (a plan of 0 or 1 points has no direction)."""
    if not path or len(path) < 2:
        return None
    return min(seg_dist(p, a, b) for a, b in zip(path, path[1:]))


def active_index(plans, t: float) -> int:
    """Index of the plan in force at sim time t: the last plan whose sim_t <= t (plan 0 before any replan was seen)."""
    k = 0
    for i, pl in enumerate(plans):
        if pl.get("sim_t", 0.0) <= t:
            k = i
    return k


def cross_track(trace, plans) -> dict:
    """trace: rows [t, x, y, ...] (truth poses, sim time); plans: [{"sim_t": t, "path": [[x, y], ...]}, ...] in the order they were seen.
    Returns max_active (each point vs the plan active at its time), max_vs_plan0, max_vs_last, per_plan (max per plan index, over the
    points it was active for) and n_plans. Any value is None when no point could be measured."""
    plans = [p for p in plans if p.get("path")]
    out = {"max_active": None, "max_vs_plan0": None, "max_vs_last": None, "per_plan": [], "n_plans": len(plans)}
    if not plans or not trace:
        return out
    per = [None] * len(plans)

    def upd(cur, v):
        return v if v is not None and (cur is None or v > cur) else cur
    for row in trace:
        t, p = row[0], (row[1], row[2])
        k = active_index(plans, t)
        da = path_dist(p, plans[k]["path"])
        if da is not None:
            per[k] = upd(per[k], da)
            out["max_active"] = upd(out["max_active"], da)
        out["max_vs_plan0"] = upd(out["max_vs_plan0"], path_dist(p, plans[0]["path"]))
        out["max_vs_last"] = upd(out["max_vs_last"], path_dist(p, plans[-1]["path"]))
    out["per_plan"] = [None if v is None else round(v, 3) for v in per]
    for k in ("max_active", "max_vs_plan0", "max_vs_last"):
        if out[k] is not None:
            out[k] = round(out[k], 3)
    return out
