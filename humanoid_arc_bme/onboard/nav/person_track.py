"""Where the person leading stands, from the head lidar. Pure logic: floor-levelled body points (N, 3) in, (x ahead, y left) out.

Only returns at upper-body height count, so the robot's own offered arm and most furniture stay out; things wider than a person (walls)
are not one. Picked up beside the offered hand, then followed by position. UNTRIED on the robot: measure mode only logs it."""
from __future__ import annotations

import numpy as np

Z = (1.0, 1.5)             # m above the floor (the lidar hangs upside down at 1.24 m: little is seen above 1.35 near by)
OWN_M = 0.35               # closer to the body axis than this is the robot itself
CELL_M, MIN_POINTS, MAX_WIDTH_M = 0.1, 8, 0.8
ACQUIRE_X, ACQUIRE_Y = (-0.3, 1.2), (0.15, 1.0)     # y: on the side of the offered hand
GATE_M, LOST_S = 0.5, 1.0


def clusters(points: np.ndarray) -> list:
    """[(x, y, n)] of the person-sized groups of returns (cells that touch are one group)."""
    p = np.asarray(points, float).reshape(-1, 3)
    r = np.hypot(p[:, 0], p[:, 1])
    p = p[(p[:, 2] >= Z[0]) & (p[:, 2] <= Z[1]) & (r >= OWN_M) & (r <= 3.0)]
    cells: dict = {}
    for i, key in enumerate(map(tuple, np.floor(p[:, :2] / CELL_M).astype(int).tolist())):
        cells.setdefault(key, []).append(i)
    out, seen = [], set()
    for start in cells:
        if start in seen:
            continue
        stack, group = [start], []
        seen.add(start)
        while stack:
            cx, cy = stack.pop()
            group += cells[(cx, cy)]
            for n in ((cx + i, cy + j) for i in (-1, 0, 1) for j in (-1, 0, 1)):
                if n in cells and n not in seen:
                    seen.add(n)
                    stack.append(n)
        q = p[group, :2]
        if len(group) >= MIN_POINTS and float(np.ptp(q, axis=0).max()) <= MAX_WIDTH_M:
            out.append((float(q[:, 0].mean()), float(q[:, 1].mean()), len(group)))
    return out


class PersonTrack:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.at, self._seen = None, 0.0

    def update(self, now: float, points, side: int):
        """side = +1 / -1: the offered hand is the left / right one. Returns (x, y) or None."""
        if self.at is not None and now - self._seen > LOST_S:
            self.at = None
        found = clusters(points)
        if self.at is None:
            near = [c for c in found if ACQUIRE_X[0] <= c[0] <= ACQUIRE_X[1] and ACQUIRE_Y[0] <= c[1] * side <= ACQUIRE_Y[1]]
            pick = min(near, key=lambda c: c[0] ** 2 + c[1] ** 2, default=None)
        else:
            d = lambda c: (c[0] - self.at[0]) ** 2 + (c[1] - self.at[1]) ** 2
            pick = min((c for c in found if d(c) <= GATE_M ** 2), key=d, default=None)
        if pick is not None:
            self.at, self._seen = (pick[0], pick[1]), now
        return self.at
