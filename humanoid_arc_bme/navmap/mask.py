from __future__ import annotations
import math
import numpy as np


class SelfHitMask:
    """Per-azimuth blind radius (m): body points closer than this (horizontal range) are the robot's own body and are dropped."""

    def __init__(self, radius_by_az, az0: float = -math.pi):
        self.r = np.asarray(radius_by_az, dtype=np.float64).ravel()
        if self.r.size < 1:
            raise ValueError("empty mask")
        self.az0 = float(az0)

    @classmethod
    def uniform(cls, r: float, n: int = 72):
        return cls(np.full(n, float(r)))

    def filter(self, points_body):
        p = np.asarray(points_body, dtype=np.float64)
        if p.size == 0:
            return p.reshape(0, 3)
        az = np.arctan2(p[:, 1], p[:, 0])
        k = np.floor(((az - self.az0) % (2 * math.pi)) / (2 * math.pi) * self.r.size).astype(int) % self.r.size
        return p[np.hypot(p[:, 0], p[:, 1]) >= self.r[k]]
