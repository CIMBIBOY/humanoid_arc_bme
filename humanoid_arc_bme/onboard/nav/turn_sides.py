"""The turn-in-place view of obstacle cells: the RADIAL distance from the body axis on each side, not the forward corridor distance. numpy only.

A turn in place sweeps a circle round the body axis (body, arms and hands about 0.3 m). Whether a cell blocks it depends on its distance
from the axis, hypot(x, y). The forward corridor distance is its x alone: a cell at (0.275, -0.325) reads 0.275 "ahead" although it is 0.43 m
off the axis, outside the swept circle (sim e2e m4/m6/m8, 2026-12-15: every turn next to a wall or desk was refused on that number).
One implementation for every distance source (nav/footprint_guard for the robot, pipeline/runner for the camera + lidar cost map).
"""

from __future__ import annotations

import math

import numpy as np

TURN_HALF_WIDTH_M = 0.50          # cells this far to a side still count for a turn in place


def radial_sides(xy: np.ndarray, cell_m: float) -> tuple[float, float]:
    """(left, right): distance from the body axis to the nearest cell ahead (x > 0, |y| <= TURN_HALF_WIDTH_M) on each side (y >= 0 left),
    reduced by half a cell (the cell's near edge, never farther than the real obstacle); inf = none. `xy` is (N, 2) in the body frame."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if len(xy) == 0:
        return math.inf, math.inf
    x, y = xy[:, 0], xy[:, 1]
    r = np.maximum(0.0, np.hypot(x, y) - 0.5 * cell_m)
    ahead = (x > 0.0) & (np.abs(y) <= TURN_HALF_WIDTH_M)
    return tuple(float(r[m].min()) if m.any() else math.inf for m in (ahead & (y >= 0.0), ahead & (y < 0.0)))
