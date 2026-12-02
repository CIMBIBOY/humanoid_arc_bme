"""Livox lidar as the distance source of the runtime's ObstacleStage: nearest obstacle ahead / behind in a corridor.

    ObstacleStage(distance=LidarDistance(livox_source))   # every drive mode (WASD, curvature, map goals) is slowed / stopped

Body-frame points (x forward, y left, z up from the ground: the extrinsics in config/autonomy.yaml put the lidar at its
mount height). A return counts as an obstacle when it lies in a corridor of +-half_width around the travel direction, between
min_range and max_range, and between z_min and z_max above the ground (the floor and overhead structure are excluded).
Returns closer than min_range are the robot's own body and arms. `min_hits` returns are needed, so one stray point cannot
stop the robot; the distance is the min_hits-th nearest.

Contract (nav/obstacle_stage.py): a float >= 0 is a reading, math.inf = nothing in range, None = no reading. None is
returned when there is no scan yet or the newest scan is older than max_age_s, and the stage then stops the robot
(fail closed). The MID-360 sees 360 degrees, so a rear reading exists, unlike the depth camera.
Placeholders until measured on the robot: every geometric default below.
"""

from __future__ import annotations

import math
import time

import numpy as np


class LidarDistance:
    def __init__(self, lidar, clock=time.monotonic, max_age_s: float = 0.3, half_width: float = 0.35, z_min: float = 0.15,
                 z_max: float = 1.3, min_range: float = 0.4, max_range: float = 3.0, min_hits: int = 3):
        if not (max_age_s > 0 and half_width > 0 and z_max > z_min and 0 <= min_range < max_range and int(min_hits) >= 1):
            raise ValueError("bad LidarDistance parameters")
        self.lidar, self.clock, self.max_age_s = lidar, clock, float(max_age_s)
        self.half_width, self.z_min, self.z_max = float(half_width), float(z_min), float(z_max)
        self.min_range, self.max_range, self.min_hits = float(min_range), float(max_range), int(min_hits)
        self._key = None
        self._d: dict[int, float] = {}

    def _compute(self, frame) -> dict[int, float]:
        p = np.asarray(frame.points, dtype=np.float64)
        if p.ndim != 2 or len(p) == 0:
            return {1: math.inf, -1: math.inf}
        band = (p[:, 2] >= self.z_min) & (p[:, 2] <= self.z_max) & (np.abs(p[:, 1]) <= self.half_width)
        x = p[band, 0]
        out = {}
        for direction in (1, -1):
            ax = x * direction
            ax = ax[(ax >= self.min_range) & (ax <= self.max_range)]
            out[direction] = math.inf if len(ax) < self.min_hits else float(np.partition(ax, self.min_hits - 1)[self.min_hits - 1])
        return out

    def __call__(self, direction: int) -> float | None:
        frame = self.lidar.latest()
        if frame is None:
            return None
        age = self.clock() - frame.stamp
        if not (0.0 <= age <= self.max_age_s):          # stale, or a clock that went backwards
            return None
        if self._key is not frame:                       # one numpy pass per scan, shared by both directions and every tick
            self._d, self._key = self._compute(frame), frame
        return self._d.get(1 if direction >= 0 else -1)

    # ------------------------------------------------------------------ read-only views for the operator UI (never called by the control loop)
    def peek(self, frame=None) -> dict:
        """What the guard sees right now, for the UI: its zone, both readings, the returns that made them and the returns it IGNORES
        because they are closer than min_range (the robot's own body / arms). Read-only: it never changes the guard state.
        Distances are the same numbers __call__ uses (the min_hits-th nearest return in the zone), so the UI shows the true cause of a stop."""
        frame = self.lidar.latest() if frame is None else frame
        zone = {"half_width": self.half_width, "z_min": self.z_min, "z_max": self.z_max, "min_range": self.min_range,
                "max_range": self.max_range, "min_hits": self.min_hits}
        if frame is None:
            return {"scan": False, "zone": zone}
        age = self.clock() - frame.stamp
        p = np.asarray(frame.points, dtype=np.float64)
        out = {"scan": True, "age_s": round(float(age), 3), "stale": not (0.0 <= age <= self.max_age_s), "n_points": int(len(p)), "zone": zone}
        stale = out["stale"]                               # the guard returns None (= stop) for a stale scan: show no reading either (review LOW-3)
        if p.ndim != 2 or len(p) == 0:
            out.update({"fwd": {"distance": None, "hits": [], "used": []}, "rear": {"distance": None, "hits": [], "used": []}, "ignored_near": []})
            return out
        band = (p[:, 2] >= self.z_min) & (p[:, 2] <= self.z_max) & (np.abs(p[:, 1]) <= self.half_width)
        b = p[band]
        for name, direction in (("fwd", 1), ("rear", -1)):
            ax = b[:, 0] * direction
            inr = (ax >= self.min_range) & (ax <= self.max_range)
            pts, rng = b[inr], ax[inr]
            order = np.argsort(rng)[:60]
            used = pts[order[:self.min_hits]]
            dist = None if len(rng) < self.min_hits else float(np.partition(rng, self.min_hits - 1)[self.min_hits - 1])
            if stale:
                dist = None
            out[name] = {"distance": dist, "hits": np.round(pts[order] * 100).astype(int).tolist(), "used": np.round(used * 100).astype(int).tolist()}
        near = b[(np.abs(b[:, 0]) < self.min_range) & (np.hypot(b[:, 0], b[:, 1]) > 0.0)]
        out["ignored_near"] = np.round(near[:80] * 100).astype(int).tolist()
        out["ignored_near_count"] = int(len(near))
        return out

    def view3d(self, max_points: int = 12000, cell: float = 0.03) -> dict:
        """peek() plus the whole scan thinned evenly (one point per `cell` metre cell, then a cap), points in whole centimetres [x,y,z,...] in the body
        frame (x forward, y left, z up from the ground). Cheap: one numpy pass at the UI poll rate (2 Hz is enough)."""
        frame = self.lidar.latest()                       # ONE frame for the readings and the points (review LOW-2)
        out = self.peek(frame)
        if frame is None:
            out["points"] = []
            return out
        p = np.asarray(frame.points, dtype=np.float64)
        if p.ndim == 2 and len(p):
            if len(p) > 4 * max_points:                       # thin first (cheap), then dedupe the cells (review MEDIUM-2: 8 ms -> ~2 ms at 20000)
                p = p[np.linspace(0, len(p) - 1, 4 * int(max_points)).astype(int)]
            p = p[np.isfinite(p).all(axis=1)]
            if len(p):
                k = np.floor(p / max(1e-3, float(cell))).astype(np.int64)
                k -= k.min(axis=0)
                m = k.max(axis=0) + 1
                key = (k[:, 0] * m[1] + k[:, 1]) * m[2] + k[:, 2]
                _, first = np.unique(key, return_index=True)
                p = p[np.sort(first)]
            if len(p) > max_points:
                p = p[np.linspace(0, len(p) - 1, int(max_points)).astype(int)]
            out["points"] = np.round(p * 100).astype(np.int32).ravel().tolist()
        else:
            out["points"] = []
        out["points_cm"] = True
        return out

