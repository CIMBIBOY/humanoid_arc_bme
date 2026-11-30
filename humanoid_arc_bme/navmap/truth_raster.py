"""Fallback grid from simple scene geometry (rectangles) for tests and for unblocking planner work. Tagged TRUTH-GEOMETRY."""
from __future__ import annotations
import math
import numpy as np
from .config import NavMapConfig
from .trav import TravGrid, classify


class Scene:
    def __init__(self, bounds=(0.0, 0.0, 10.0, 10.0), level_z: float = 0.0):
        self.bounds = tuple(map(float, bounds))
        self.level_z = level_z
        self.ops: list = []

    def _add(self, kind, rect, **kw):
        x0, y0, x1, y1 = rect
        self.ops.append((kind, (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), kw))
        return self

    def wall(self, x0, y0, x1, y1):
        return self._add("obs", (x0, y0, x1, y1))

    def box(self, x0, y0, x1, y1, height=0.4):
        return self._add("obs", (x0, y0, x1, y1)) if height >= 0.10 else self

    def floor_patch(self, rect, z):
        return self._add("floor", rect, z=z)

    def ramp(self, rect, axis, z0, z1):
        return self._add("ramp", rect, axis=axis, z0=z0, z1=z1)

    def stairs(self, rect, axis, n, rise):
        return self._add("stairs", rect, axis=axis, n=n, rise=rise)

    def drop(self, rect, depth=0.5):
        return self._add("floor", rect, z=self.level_z - depth)

    def unseen(self, rect):
        return self._add("unseen", rect)

    def unknown(self, rect):
        return self._add("unknown", rect)

    def wall_with_door(self, x, y0, y1, door_y0, door_y1, thickness=0.10):
        """Wall along y at x (vertical in plan) with a gap [door_y0, door_y1]."""
        h = thickness / 2
        self.wall(x - h, y0, x + h, door_y0)
        self.wall(x - h, door_y1, x + h, y1)
        return self

    def rasterise(self, cfg: NavMapConfig | None = None, res: float | None = None, floor_known_default: bool = True) -> TravGrid:
        cfg = cfg or NavMapConfig()
        res = res or cfg.resolution
        bx0, by0, bx1, by1 = self.bounds
        ox, oy = math.floor(bx0 / res) * res, math.floor(by0 / res) * res
        W, H = int(math.ceil((bx1 - ox) / res)), int(math.ceil((by1 - oy) / res))
        xs = ox + (np.arange(W) + 0.5) * res
        ys = oy + (np.arange(H) + 0.5) * res
        X, Y = np.meshgrid(xs, ys)
        floor_z = np.full((H, W), self.level_z if floor_known_default else np.nan, np.float32)
        obs = np.zeros((H, W), np.uint8)
        carve = np.zeros((H, W), np.uint8)
        for kind, (x0, y0, x1, y1), kw in self.ops:
            m = (X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)
            if kind == "obs":
                obs[m] = 10
            elif kind == "floor":
                floor_z[m] = kw["z"]; obs[m] = 0; carve[m] = 0
            elif kind in ("ramp", "stairs"):
                if kw["axis"] == "x":
                    f = np.clip((X - x0) / max(x1 - x0, 1e-9), 0, 1)
                else:
                    f = np.clip((Y - y0) / max(y1 - y0, 1e-9), 0, 1)
                if kind == "ramp":
                    z = kw["z0"] + f * (kw["z1"] - kw["z0"])
                else:
                    z = np.minimum(np.floor(f * kw["n"]), kw["n"] - 1) * kw["rise"] + kw["rise"] + self.level_z
                floor_z[m] = z[m]; obs[m] = 0
            elif kind == "unseen":
                floor_z[m] = np.nan; carve[m] = 5; obs[m] = 0
            elif kind == "unknown":
                floor_z[m] = np.nan; carve[m] = 0; obs[m] = 0
        cls, step, slope = classify(floor_z, obs, carve, self.level_z, cfg)
        return TravGrid(ox, oy, res, cls, floor_z, obs, carve, slope, step, self.level_z, {"source": "TRUTH-GEOMETRY", "mount": cfg.mount})
