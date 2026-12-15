"""Distance to the nearest obstacle cell along the path the body is about to take, turn included. numpy only.

The straight corridor of the guard looks ahead along the travel heading and ignores the yaw rate: a wall straight ahead that the robot
is turning away from still caps its speed, and a wall on the inside of a curve is not seen. Here the path is an arc of curvature
k = wz / v (v = speed along the heading), swept by a band of half width `half_width`. Because the body starts to turn about
`lag_s` after the command (robot logs 2026-12-14), the first `v * lag_s` metres are ALSO checked straight along the heading.
Cells are in the body frame (x forward, y left), as FootprintGuard keeps them. A cell's distance is its arc length minus half a cell.
"""

from __future__ import annotations

import math

import numpy as np

MIN_CURVE_R_M = 0.30        # a tighter arc is a turn in place: the turn rules judge that, the band is clamped to this radius


def _band_distance(xy: np.ndarray, h: float, kappa: float, half_width: float, max_range: float) -> tuple[float, np.ndarray | None]:
    """Nearest cell in the band along an arc of curvature `kappa` (left +) that starts along heading `h`. (inf, None) = none."""
    c, s = math.cos(h), math.sin(h)
    u = xy[:, 0] * c + xy[:, 1] * s                    # along the heading
    w = -xy[:, 0] * s + xy[:, 1] * c                   # to its left
    if abs(kappa) < 1e-3:
        arc, off = u, w
    else:
        r = 1.0 / abs(kappa)
        wl = w if kappa > 0 else -w                    # mirror so the centre is at (0, r)
        rad = np.hypot(u, wl - r)
        off = rad - r                                  # lateral offset from the path (> 0 outside the curve)
        phi = np.arctan2(u, r - wl)                    # angle swept about the centre
        arc = np.where(phi >= 0.0, r * phi, np.inf)
    m = (arc > 0.0) & (arc <= max_range) & (np.abs(off) <= half_width)
    if not m.any():
        return math.inf, None
    i = int(np.argmin(np.where(m, arc, np.inf)))
    return float(arc[i]), xy[i]


def arc_distance(cells: np.ndarray, vx: float, vy: float, wz_list, *, half_width: float, max_range: float, cell_m: float,
                 lag_s: float = 1.3, extra_half_m: float = 0.05, wz_min: float = 0.05) -> float:
    """Distance (m) along the commanded path to the nearest cell; inf = nothing. `wz_list`: yaw rates to cover (commanded and measured),
    the nearest result counts. With |wz| below `wz_min` the path is the straight corridor, as before."""
    xy = np.asarray(cells, dtype=float)
    xy = xy.reshape(-1, xy.shape[-1])[:, :2] if xy.size else np.zeros((0, 2))
    v = math.hypot(vx, vy)
    if len(xy) == 0 or v <= 1e-6:
        return math.inf
    h = math.atan2(vy, vx)
    best = math.inf
    straight_len = min(max_range, v * max(0.0, lag_s))
    for wz in dict.fromkeys(round(float(w), 3) for w in wz_list):
        turning = abs(wz) >= wz_min
        hw = half_width + (extra_half_m if turning else 0.0)
        if turning:
            kappa = wz / v
            kappa = math.copysign(min(abs(kappa), 1.0 / MIN_CURVE_R_M), kappa)
            d, _ = _band_distance(xy, h, kappa, hw, max_range)
            best = min(best, d)
            if straight_len > 0.0:                    # the body still goes the old way for the lag
                d, _ = _band_distance(xy, h, 0.0, half_width, straight_len)
                best = min(best, d)
        else:
            d, _ = _band_distance(xy, h, 0.0, hw, max_range)
            best = min(best, d)
    return math.inf if math.isinf(best) else max(0.0, best - 0.5 * cell_m)
