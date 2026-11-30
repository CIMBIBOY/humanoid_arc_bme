"""Lidar self-hit side bands (sim click-to-go 2026-11-28): under SONIC the arms hang forward and the lidar sees the robot's OWN hands
(Isaac: 0.30-0.38 m ahead, 0.14-0.27 m to the side, 0.6-1.36 m above the floor; Dex3 hand extent ~0.16 m, larger than the 0.10 m arm
mask). A band is (x_min, x_max, y_inner, y_outer, z_min, z_max) in the body frame (x forward, z above the floor) and masks lidar
points with x_min <= x <= x_max, y_inner <= |y| <= y_outer, z_min <= z <= z_max on BOTH sides. Never the centre line: y_inner must be
>= MIN_Y_INNER, so a wall, a pole or a person straight ahead is still seen. numpy only.

TRADE-OFF (the default HAND_BANDS): a thin object at lateral 0.12-0.35 m within 0.55 m ahead and 0.45-1.40 m high (a pole beside the
path, a person's leg next to the robot) is invisible to the lidar while it is inside the band; it is seen as soon as it is farther
than 0.55 m (the obstacle memory then keeps it) or lower than 0.45 m (where the head lidar sees that low at all)."""
from __future__ import annotations

import math

import numpy as np

MIN_Y_INNER = 0.10
HAND_BANDS = ((0.0, 0.55, 0.12, 0.35, 0.45, 1.40),)


def parse_bands(spec) -> tuple:
    """Validated tuple of bands from a config value (list of 6-lists) or (); raises ValueError."""
    if spec is None:
        return ()
    out = []
    for b in spec:
        b = tuple(float(v) for v in b)
        if len(b) != 6 or not all(math.isfinite(v) for v in b):
            raise ValueError("self band: (x_min, x_max, y_inner, y_outer, z_min, z_max)")
        x0, x1, yi, yo, z0, z1 = b
        if not (0.0 <= x0 < x1 <= 0.6 and MIN_Y_INNER <= yi < yo <= 0.5 and 0.15 <= z0 < z1):
            raise ValueError(f"self band {b}: need 0 <= x_min < x_max <= 0.6, {MIN_Y_INNER} <= y_inner < y_outer <= 0.5 (never the "
                             "centre line), 0.15 <= z_min < z_max")
        out.append(b)
    return tuple(out)


def band_keep(points, bands) -> np.ndarray:
    """Boolean keep-mask (True = not a self-hit) for (N, >=3) body-frame points."""
    p = np.asarray(points, dtype=np.float64)
    keep = np.ones(len(p), dtype=bool)
    if not len(p) or not bands:
        return keep
    ay = np.abs(p[:, 1])
    for x0, x1, yi, yo, z0, z1 in bands:
        keep &= ~((p[:, 0] >= x0) & (p[:, 0] <= x1) & (ay >= yi) & (ay <= yo) & (p[:, 2] >= z0) & (p[:, 2] <= z1))
    return keep
