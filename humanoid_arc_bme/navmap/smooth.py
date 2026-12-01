"""Corner rounding for the planner's string-pulled polyline (pure python, no numpy needed on the robot).

The planner returns the SHORTEST polyline: straight legs with sharp vertices at obstacle edges. Walked leg by leg that is stop-and-go; this
turns every interior vertex into a circular arc tangent to both legs (radius <= `radius_m`, shrunk where the legs are short), so the route
is continuous in heading and the follower can feed a steady yaw rate. An arc is kept only if every piece of the rounded route is still
free in the map (`free(a, b)`); otherwise the tangent length is halved (3 tries) and then the vertex stays sharp. Straight stretches keep
their two end points only (the Route message is limited to ROUTE_MAX_POINTS), arcs get a point every <= `arc_step_rad`.
"""
from __future__ import annotations

import math


def _unit(a, b):
    d = math.dist(a, b)
    return ((b[0] - a[0]) / d, (b[1] - a[1]) / d) if d > 1e-9 else (0.0, 0.0)


def _arc(p, u, w, T, r, step):
    """Points of the arc replacing the corner p (incoming direction u, outgoing w, tangent length T, radius r), entry..exit inclusive."""
    ex, ey = p[0] - u[0] * T, p[1] - u[1] * T
    cross = u[0] * w[1] - u[1] * w[0]
    side = 1.0 if cross > 0 else -1.0                         # +1: left turn
    cx, cy = ex - u[1] * side * r, ey + u[0] * side * r        # centre: entry + the normal towards the inside of the turn * r
    a0 = math.atan2(ey - cy, ex - cx)
    theta = math.acos(max(-1.0, min(1.0, u[0] * w[0] + u[1] * w[1])))
    n = max(1, int(math.ceil(theta / step)))
    return [(cx + r * math.cos(a0 + side * theta * k / n), cy + r * math.sin(a0 + side * theta * k / n)) for k in range(n + 1)]


def round_corners(pts, radius_m: float, free=None, arc_step_rad: float = 0.3, min_turn_rad: float = 0.08, max_points: int | None = None):
    """pts: [(x, y), ...] first = where the route starts. Returns the rounded polyline (same first and last point)."""
    pts = [(float(p[0]), float(p[1])) for p in pts]
    if radius_m <= 0.0 or len(pts) < 3:
        return pts
    seg = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        p = pts[i]
        u, w = _unit(pts[i - 1], p), _unit(p, pts[i + 1])
        theta = math.acos(max(-1.0, min(1.0, u[0] * w[0] + u[1] * w[1])))
        if theta < min_turn_rad or theta > math.pi - 0.05:     # (almost) straight, or a U-turn (not roundable)
            out.append(p)
            continue
        half = math.tan(theta / 2.0)
        cap = 0.5 * min(seg[i - 1], seg[i])                    # the neighbours' arcs may each use half of a shared leg
        T = min(radius_m * half, cap)
        placed = False
        for _ in range(4):
            r = T / half
            if r < 0.25 * radius_m:                            # a leg too short for a real arc: keep the corner (the carrot rounds it)
                break
            arc = _arc(p, u, w, T, r, arc_step_rad)
            prev = out[-1]
            if free is None or (free(prev, arc[0]) and all(free(a, b) for a, b in zip(arc, arc[1:])) and free(arc[-1], pts[i + 1])):
                out.extend(arc)
                placed = True
                break
            T *= 0.5
        if not placed:
            out.append(p)
    out.append(pts[-1])
    if max_points is not None and len(out) > max_points and arc_step_rad < 1.2:
        return round_corners(pts, radius_m, free, arc_step_rad * 1.5, min_turn_rad, max_points)
    return out
