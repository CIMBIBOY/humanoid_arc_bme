"""Where an object must sit in the Dex3 right hand for the vertical-descent grasp (pick skill grasp_style "top"), from the hand's MEASURED
collision points. numpy only.

The data file (config/dex3_right_hand_hull.json, written by scripts/isaac/hand_hull_dump.py from the asset the simulator uses) holds the
hand's collision points in the right_wrist_yaw_link frame at closures 0, 0.25, ..., 1 of the grip command. In the "top" grasp the wrist z axis
is world up and so is the object's axis: the object is a footprint in the wrist xy plane (disc or rectangle) extruded over its height, standing
on a support (table) at its base.

A pocket c (object centre in the wrist frame) is FEASIBLE when
  1. clearance: on the way down the open hand never enters the object. The hand descends from above, so every open-hand point below the
     object's top passes through the object's height band: each must stay outside the footprint grown by `margin_m`;
  2. support: no hand point, open or closing, goes below the object's base + `margin_m` (the hand must not press on the table);
  3. contact: the thumb, the index and the middle finger each touch the object (a finger point inside the footprint and inside the height
     band) at a closure of at most `contact_closure_max`; the fingers are position-controlled, the rest of the stroke is squeeze;
  4. opposition: the thumb's first contact and the fingers' first contacts lie on opposite sides of the axis (angle >= `opposition_min_deg`),
     so the squeeze holds the object instead of pushing it out.
The chosen pocket is the feasible grid point farthest from any infeasible one (an L-infinity erosion of the feasible set): every pocket
within `tolerance_m` of it, in any direction, is also feasible. `tolerance_m` is therefore the positioning error the grasp absorbs, and the
skill uses it as its alignment limit instead of a hand-picked number.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

FINGERS = {"thumb": ("thumb_1", "thumb_2"), "index": ("index_0", "index_1"), "middle": ("middle_0", "middle_1")}


@dataclass(frozen=True)
class HandHull:
    closures: tuple[float, ...]   # ascending, closures[0] == 0 (open)
    points: tuple[dict, ...]       # per closure: link name -> (N, 3) wrist-frame points


@dataclass(frozen=True)
class Footprint:
    """Object cross-section in the wrist xy plane, centred at the origin: a disc (radius_m > 0) or a rectangle (half sizes along its own
    axes, turned by yaw_rad about the wrist z axis), extruded over height_m."""
    height_m: float
    radius_m: float = 0.0
    half_xy: tuple[float, float] = (0.0, 0.0)
    yaw_rad: float = 0.0

    def signed_distance(self, xy: np.ndarray) -> np.ndarray:
        """Signed distance of xy points (relative to the object centre, last axis 2) to the footprint boundary; < 0 inside."""
        if self.radius_m > 0.0:
            return np.linalg.norm(xy, axis=-1) - self.radius_m
        c, s = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
        u = np.stack([c * xy[..., 0] + s * xy[..., 1], -s * xy[..., 0] + c * xy[..., 1]], axis=-1)
        q = np.abs(u) - np.asarray(self.half_xy)
        return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)

    @classmethod
    def box(cls, height_m: float, size_xy: tuple, yaw_rad: float, yaw_step_rad: float = math.radians(5.0)) -> "Footprint":
        """A box footprint in its canonical form, so equal shapes compare (and cache) equal: the rectangle is symmetric under a half turn, and
        a quarter turn swaps its sides, so the yaw is reduced to [0, pi/2) and rounded to yaw_step_rad. The rounding moves a corner by at most
        |half diagonal| * yaw_step / 2 (2 mm for a 10 cm box at 5 deg), well inside the clearance margin."""
        hx, hy = size_xy[0] / 2.0, size_xy[1] / 2.0
        y = yaw_rad % math.pi
        if y >= math.pi / 2:
            y, hx, hy = y - math.pi / 2, hy, hx
        y = round(y / yaw_step_rad) * yaw_step_rad
        if y >= math.pi / 2 - 1e-9:
            y, hx, hy = 0.0, hy, hx
        return cls(float(height_m), half_xy=(float(hx), float(hy)), yaw_rad=float(y))


@dataclass(frozen=True)
class Pocket:
    centre: tuple[float, float, float]   # object centre in the wrist frame
    tolerance_m: float                   # every pocket within this distance (any direction) is feasible too
    contact_closure: dict                # finger -> first sampled closure at which it touches, at the chosen pocket


def load_hull(path: str | Path) -> HandHull:
    d = json.loads(Path(path).read_text())
    keys = sorted(d["closures"], key=float)
    if not keys or float(keys[0]) != 0.0:
        raise ValueError(f"{path}: the open hand (closure 0) is missing")
    pts = tuple({ln: np.asarray(p, float).reshape(-1, 3) for ln, p in d["closures"][k]["points"].items()} for k in keys)
    return HandHull(tuple(float(k) for k in keys), pts)


@lru_cache(maxsize=4)
def cached_hull(path: str) -> HandHull:
    return load_hull(path)


def _feasibility(hull: HandHull, fp: Footprint, centres: np.ndarray, margin_m: float, contact_closure_max: float,
                 opposition_min_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """(feasible (M,), first-contact closure (M, 3) for thumb / index / middle, inf = none) for M candidate centres (M, 3)."""
    h2 = fp.height_m / 2.0
    cz = centres[:, 2]
    all_pts = np.vstack([p for pts in hull.points for p in pts.values()])
    ok = all_pts[:, 2].min() >= cz - h2 + margin_m                                     # 2. support
    open_pts = np.vstack(list(hull.points[0].values()))
    d_open = fp.signed_distance(open_pts[None, :, :2] - centres[:, None, :2])           # (M, N)
    below_top = open_pts[None, :, 2] <= (cz + h2)[:, None]
    ok &= np.where(below_top, d_open, np.inf).min(axis=1) >= margin_m                     # 1. clearance
    first = np.full((len(centres), 3), np.inf)
    where = np.zeros((len(centres), 3, 2))
    for cl, pts in zip(hull.closures, hull.points):
        for k, links in enumerate(FINGERS.values()):
            p = np.vstack([pts[ln] for ln in links if ln in pts])
            rel = p[None, :, :] - centres[:, None, :]
            inside = (fp.signed_distance(rel[..., :2]) <= 0.0) & (np.abs(rel[..., 2]) <= h2)
            new = inside.any(axis=1) & ~np.isfinite(first[:, k])
            if new.any():
                first[new, k] = cl
                w = inside[new][..., None]
                where[new, k] = (rel[new, :, :2] * w).sum(axis=1) / w.sum(axis=1)
    ok &= (first <= contact_closure_max).all(axis=1)                                     # 3. contact
    fing = where[:, 1] + where[:, 2]
    nt, nf = np.linalg.norm(where[:, 0], axis=1), np.linalg.norm(fing, axis=1)
    cosang = np.einsum("ij,ij->i", where[:, 0], fing) / np.maximum(nt * nf, 1e-9)
    ok &= (nt > 1e-6) & (nf > 1e-6) & (cosang <= math.cos(math.radians(opposition_min_deg)))   # 4. opposition
    return ok, first


def solve_pocket(hull: HandHull, fp: Footprint, *, margin_m: float = 0.006, contact_closure_max: float = 0.75,
                 opposition_min_deg: float = 120.0, x_range=(0.04, 0.22), y_range=(-0.02, 0.14), z_range=(-0.06, 0.06),
                 step_m: float = 0.005) -> Pocket | None:
    """The most error-tolerant feasible pocket (module docstring), or None when no grid point is feasible."""
    xs = np.arange(x_range[0], x_range[1] + 1e-9, step_m)
    ys = np.arange(y_range[0], y_range[1] + 1e-9, step_m)
    zs = np.arange(z_range[0], z_range[1] + 1e-9, step_m)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    centres = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    parts = [_feasibility(hull, fp, centres[i:i + 1024], margin_m, contact_closure_max, opposition_min_deg)
             for i in range(0, len(centres), 1024)]                # chunks: bounded memory on the robot computer
    ok, first = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    grid = ok.reshape(X.shape)
    if not grid.any():
        return None
    depth = np.zeros(grid.shape, int)                    # L-infinity erosion count: cells survive k erosions -> tolerance k * step
    cur = grid.copy()
    while cur.any():
        depth[cur] += 1
        er = cur.copy()
        er[0, :, :] = er[-1, :, :] = False
        er[:, 0, :] = er[:, -1, :] = False
        er[:, :, 0] = er[:, :, -1] = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx or dy or dz:
                        er &= np.roll(cur, (dx, dy, dz), axis=(0, 1, 2))
        cur = er
    i = int(np.argmax(depth.ravel()))
    return Pocket(tuple(round(float(v), 4) for v in centres[i]), round((int(depth.ravel()[i]) - 1) * step_m, 4),
                  dict(zip(FINGERS, (float(v) for v in first[i]))))
