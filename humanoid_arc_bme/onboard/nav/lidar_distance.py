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
