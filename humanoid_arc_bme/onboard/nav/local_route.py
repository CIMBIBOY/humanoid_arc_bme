"""A short way to the followed person around what the obstacle guard sees NOW (body frame). Pure logic, no map and no pose: the saved map
keeps the trail of the person walking ahead and would block the way behind them.

Cells nobody has seen count as free: the obstacle stage still stops the walk before anything it sees."""
from __future__ import annotations

import heapq
import math

import numpy as np

RES = 0.1
X, Y = (-1.05, 3.25), (-2.05, 2.05)     # cell centres on multiples of RES: the robot is in the middle of its cell
RADII = (0.35, 0.3, 0.26)        # keep this far from obstacles; narrower only where no way is found (a door). Guard corridor: 0.25
NEAR_M, NEAR_COST = 0.2, 3.0     # prefer the middle: a cell this close to the kept distance costs more
ARRIVE_M = 0.55                  # this close to the person is there
AHEAD_M = 0.6                    # the point handed to the walker: this far along the way


def _grow(mask: np.ndarray, radius_m: float) -> np.ndarray:
    r = int(radius_m / RES)
    out = mask.copy()
    pad = np.pad(mask, r)
    for i in range(-r, r + 1):
        for j in range(-r, r + 1):
            if math.hypot(i, j) * RES <= radius_m + 1e-9:
                out |= pad[r + i:r + i + mask.shape[0], r + j:r + j + mask.shape[1]]
    return out


def route(cells, goal) -> list:
    """[(x, y), ...] from the robot (0, 0) towards goal, or [] when there is none."""
    shape = (int(round((X[1] - X[0]) / RES)), int(round((Y[1] - Y[0]) / RES)))
    occ = np.zeros(shape, bool)
    c = np.asarray(cells, float).reshape(-1, 2)
    ij = np.floor((c - (X[0], Y[0])) / RES).astype(int)
    ij = ij[np.all((ij >= 0) & (ij < shape), axis=1)]
    occ[ij[:, 0], ij[:, 1]] = True
    centre = lambda i, j: (X[0] + (i + 0.5) * RES, Y[0] + (j + 0.5) * RES)
    start = (int(round(-X[0] / RES - 0.5)), int(round(-Y[0] / RES - 0.5)))
    xs, ys = np.meshgrid(X[0] + (np.arange(shape[0]) + 0.5) * RES, Y[0] + (np.arange(shape[1]) + 0.5) * RES, indexing="ij")
    near_start = np.hypot(xs, ys) <= 0.3
    for radius in RADII:
        blocked = _grow(occ, radius) & ~(near_start & ~occ)          # standing close to something: leaving is allowed
        soft = _grow(occ, radius + NEAR_M)
        best, prev, queue = {start: 0.0}, {}, [(0.0, start)]
        while queue:
            d, at = heapq.heappop(queue)
            if d > best[at]:
                continue
            x, y = centre(*at)
            if math.hypot(x - goal[0], y - goal[1]) <= ARRIVE_M:
                path = [(x, y)]
                while at in prev:
                    at = prev[at]
                    path.append(centre(*at))
                return path[::-1]
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    n = (at[0] + di, at[1] + dj)
                    if (di or dj) and 0 <= n[0] < shape[0] and 0 <= n[1] < shape[1] and not blocked[n]:
                        nd = d + math.hypot(di, dj) * (NEAR_COST if soft[n] else 1.0)
                        if nd < best.get(n, math.inf):
                            best[n], prev[n] = nd, at
                            heapq.heappush(queue, (nd, n))
    return []


def steer(cells, goal):
    """The point (x, y) to walk towards now: AHEAD_M along the way. None = nothing in the straight line (or no way): straight at the person."""
    c = np.asarray(cells, float).reshape(-1, 2)
    length = math.hypot(*goal)
    if length <= ARRIVE_M or not len(c):
        return None
    u = np.asarray(goal, float) / length
    along = c @ u
    across = np.abs(c @ (-u[1], u[0]))
    if not np.any((along > 0.0) & (along < length - 0.35) & (across <= RADII[1])):
        return None
    path = route(c, goal)
    if not path:
        return None
    walked = 0.0
    for a, b in zip(path, path[1:]):
        walked += math.dist(a, b)
        if walked >= AHEAD_M:
            return b
    return path[-1]
