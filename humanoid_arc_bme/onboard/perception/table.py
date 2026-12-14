"""The table under an object, from the depth picture (YOLO gives no heights): the arm lifts past its edge before it reaches."""
from __future__ import annotations

import numpy as np

from ..pipeline.perception.sensing import depth_to_points

BIN_M = 0.02
MIN_POINTS = 120                 # of the stride-4 picture


def find_table(depth, x: float, y: float, z: float):
    """(height above the floor, near edge ahead of the body) of the flat surface below the object at body (x, y, z), or None."""
    if depth is None:
        return None
    p = depth_to_points(depth, max_range=2.0, stride=4)
    p = p[(np.abs(p[:, 1] - y) < 0.35) & (p[:, 0] > 0.05) & (p[:, 0] < x + 0.35) & (p[:, 2] > 0.35) & (p[:, 2] < z - 0.03)]
    if len(p) < MIN_POINTS:
        return None
    hist, edges = np.histogram(p[:, 2], bins=np.arange(0.35, z, BIN_M))
    if len(hist) == 0 or hist.max() < MIN_POINTS:
        return None
    mid = edges[int(hist.argmax())] + BIN_M / 2
    flat = p[np.abs(p[:, 2] - mid) <= BIN_M]
    return float(np.median(flat[:, 2])), float(np.percentile(flat[:, 0], 2))
