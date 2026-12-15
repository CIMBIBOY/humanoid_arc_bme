"""Read-only 2D costmap of the accumulated lidar voxel map (runtime/mapview.py), for the operator page. Nothing drives from it.

Occupied: a floor cell holding a voxel between z_min and z_max above the floor. Margin: free cells within `inflate_m` of one (the room the
body needs). The floor height is taken from the voxels near the robot (a low percentile), so no assumption about the pose's height.
Cells not seen for `recent_s` are reported separately ("old"): the map only adds voxels, so a person who walked by stays in it.
"""

from __future__ import annotations

import numpy as np

from .planner2d import floor_height, supported


def costmap(idx: np.ndarray, stamps: np.ndarray, voxel: float, pose_xy, now: float, radius: float = 6.0, z_min: float = 0.15,
            z_max: float = 1.30, inflate_m: float = 0.35, recent_s: float = 30.0, body_m: float = 0.30) -> dict:
    """idx: (N, 3) voxel indices in odom; stamps: (N,) last seen. Returns cell indices (multiply by `res`, odom) as flat [ix, iy, ...]."""
    out = {"res": voxel, "inflate_m": inflate_m, "floor_z": None, "occupied": [], "old": [], "margin": []}
    if len(idx) == 0 or pose_xy is None:
        return out
    n = int(round(radius / voxel))
    c = np.floor(np.asarray(pose_xy, float) / voxel).astype(np.int64)
    ij = idx[:, :2].astype(np.int64) - c + n                       # window coordinates, robot in the middle
    inside = np.all((ij >= 0) & (ij <= 2 * n), axis=1)
    if not inside.any():
        return out
    ij, z, t = ij[inside], (idx[inside, 2] + 0.5) * voxel, stamps[inside]
    # never seen: no voxel at any height (floor included), on a 2x coarser grid to keep the reply small
    half = (2 * n + 2) // 2
    seen = np.zeros((half, half), dtype=bool)
    base = (c - n) // 2
    seen_ij = np.clip((ij + c - n) // 2 - base, 0, half - 1)
    seen[seen_ij[:, 0], seen_ij[:, 1]] = True
    out.update(unknown=(np.argwhere(~seen) + base).ravel().tolist(), unknown_res=2 * voxel)
    near = np.hypot(ij[:, 0] - n, ij[:, 1] - n) * voxel <= 3.0
    floor = floor_height(z, near, voxel)
    band = supported(idx[inside], (z - floor >= z_min) & (z - floor <= z_max))
    size = 2 * n + 1
    occ = np.zeros((size, size), dtype=bool)
    fresh = np.zeros_like(occ)
    occ[ij[band, 0], ij[band, 1]] = True
    if body_m > 0:                                                  # the robot's own body (legs, arms, stand) is no obstacle: the same idea as the guard's body_inside_m
        xx, yy = np.ogrid[:size, :size]
        occ &= np.hypot(xx - n, yy - n) * voxel > body_m
    r = band & (now - t <= recent_s)
    fresh[ij[r, 0], ij[r, 1]] = True
    fresh &= occ
    k = int(np.ceil(inflate_m / voxel))
    grown = np.zeros_like(occ)
    for dx in range(-k, k + 1):
        for dy in range(-k, k + 1):
            if (dx * dx + dy * dy) * voxel * voxel <= inflate_m ** 2 + 1e-9:
                grown[max(0, dx):size + min(0, dx), max(0, dy):size + min(0, dy)] |= \
                    occ[max(0, -dx):size + min(0, -dx), max(0, -dy):size + min(0, -dy)]
    cells = lambda m: (np.argwhere(m) - n + c).ravel().tolist()
    out.update(floor_z=round(floor, 3), occupied=cells(fresh), old=cells(occ & ~fresh), margin=cells(grown & ~occ))
    return out
