"""2.5D traversability grid + the shared classifier."""
from __future__ import annotations
import json
import math
import struct
from dataclasses import dataclass, field
import numpy as np
from .config import NavMapConfig

UNKNOWN, FLOOR, OBSTACLE, CARVED, RAMP, STEP, STAIR, DROP, RAISED, STEEP = range(10)
CLASS_NAMES = ["unknown", "floor", "obstacle", "carved", "ramp", "step", "stair", "drop", "raised", "steep"]


def _shift(a, dy, dx, fill):
    """b[y, x] = a[y+dy, x+dx], outside -> fill."""
    h, w = a.shape
    b = np.full_like(a, fill)
    ys, ye = max(0, -dy), min(h, h - dy)
    xs, xe = max(0, -dx), min(w, w - dx)
    if ys < ye and xs < xe:
        b[ys:ye, xs:xe] = a[ys + dy:ye + dy, xs + dx:xe + dx]
    return b


def median3(floor_z):
    """3x3 median of the known floor heights (edge-preserving denoise); unknown cells stay unknown."""
    f = floor_z.astype(np.float32)
    stack = np.stack([_shift(f, dy, dx, np.nan) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    cnt = np.isfinite(stack).sum(0)
    srt = np.sort(stack, axis=0)                      # NaN sorts last
    idx = np.clip((cnt - 1) // 2, 0, 8)
    med = np.take_along_axis(srt, idx[None], 0)[0]
    return np.where(np.isfinite(f) & (cnt > 0), med, np.nan).astype(np.float32)


def step_height(floor_z):
    """Max |dz| to the 8 neighbours of the 3x3-median floor where both cells are known (0 where none)."""
    f = median3(floor_z)
    out = np.zeros(f.shape, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            n = _shift(f, dy, dx, np.nan)
            out = np.fmax(out, np.abs(f - n))  # fmax ignores NaN
    return out


def _box_sum(a, hw):
    c = np.cumsum(np.cumsum(np.pad(a, ((hw + 1, hw), (hw + 1, hw))), 0), 1)
    k = 2 * hw + 1
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def slope_deg(floor_z, res, hw):
    """Local plane fit (least squares over a (2hw+1)^2 window of known floor cells) -> slope in degrees. 0 where < 9 cells."""
    h, w = floor_z.shape
    m = np.isfinite(floor_z)
    z = np.where(m, floor_z, 0.0).astype(np.float64)
    mf = m.astype(np.float64)
    X = np.broadcast_to(np.arange(w, dtype=np.float64)[None, :], (h, w))
    Y = np.broadcast_to(np.arange(h, dtype=np.float64)[:, None], (h, w))
    X, Y = X - w / 2, Y - h / 2
    bs = lambda a: _box_sum(a, hw)
    n, sz = bs(mf), bs(z)
    sx, sy = bs(mf * X), bs(mf * Y)
    sxx, syy = bs(mf * X * X), bs(mf * Y * Y)
    sxz, syz = bs(z * X), bs(z * Y)
    dx, dy = n * sxx - sx * sx, n * syy - sy * sy
    with np.errstate(divide="ignore", invalid="ignore"):
        gx = np.where(dx > 1e-6, (n * sxz - sx * sz) / np.where(dx > 1e-6, dx, 1), 0.0)
        gy = np.where(dy > 1e-6, (n * syz - sy * sz) / np.where(dy > 1e-6, dy, 1), 0.0)
    g = np.hypot(gx, gy) / res
    g[n < 9] = 0.0
    return np.degrees(np.arctan(g)).astype(np.float32)


def _window_minmax(f, hw):
    big = np.float32(1e9)
    lo = np.where(np.isfinite(f), f, big)
    hi = np.where(np.isfinite(f), f, -big)
    for ax in (0, 1):
        l2, h2 = lo.copy(), hi.copy()
        for d in range(-hw, hw + 1):
            if d == 0:
                continue
            dy, dx = (d, 0) if ax == 0 else (0, d)
            l2 = np.minimum(l2, _shift(lo, dy, dx, big))
            h2 = np.maximum(h2, _shift(hi, dy, dx, -big))
        lo, hi = l2, h2
    return lo, hi


def fill_pinholes(floor_z, obs_n, cfg: NavMapConfig):
    """One-cell holes in a seen floor (a cell no return happened to fall into) take the mean of their neighbours when >= 6 of the 8 are known
    and their heights agree within the step limit. Modifies floor_z in place."""
    known = np.isfinite(floor_z)
    f = floor_z.astype(np.float32)
    cnt = np.zeros(f.shape, np.int32)
    tot = np.zeros(f.shape, np.float32)
    lo = np.full(f.shape, np.inf, np.float32)
    hi = np.full(f.shape, -np.inf, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            n = _shift(f, dy, dx, np.nan)
            k = np.isfinite(n)
            cnt += k
            tot += np.where(k, n, 0)
            lo = np.minimum(lo, np.where(k, n, np.inf))
            hi = np.maximum(hi, np.where(k, n, -np.inf))
    fill = (~known) & (obs_n < cfg.obs_min_hits) & (cnt >= 6) & ((hi - lo) <= cfg.step_max_m)
    floor_z[fill] = (tot / np.maximum(cnt, 1))[fill]
    return int(fill.sum())


def classify(floor_z, obs_n, carve_n, level_z, cfg: NavMapConfig):
    """-> (cls uint8, step_m float32, slope_deg float32). floor_z NaN = floor never seen. Fills one-cell holes in floor_z in place."""
    fill_pinholes(floor_z, obs_n, cfg)
    known = np.isfinite(floor_z)
    obs = obs_n >= cfg.obs_min_hits
    step = step_height(floor_z)
    slope = slope_deg(floor_z, cfg.resolution, cfg.slope_half_window_cells)
    cls = np.full(floor_z.shape, UNKNOWN, np.uint8)
    cls[(~known) & (carve_n >= cfg.carve_min)] = CARVED
    k = known.copy()
    cls[k] = FLOOR
    if cfg.ramp_deg < cfg.steep_deg:
        cls[k & (slope > cfg.ramp_deg)] = RAMP
    cls[k & (slope > cfg.steep_deg)] = STEEP
    if level_z is not None and np.isfinite(level_z):
        cls[k & (floor_z > level_z + cfg.raised_m)] = RAISED
    st = k & (step > cfg.step_max_m)
    if st.any():
        hw = int(round(0.5 / cfg.resolution))
        lo, hi = _window_minmax(floor_z, hw)
        rng = np.where(k, hi - lo, 0.0)
        stair = st & (rng >= 1.6 * step) & (step <= cfg.drop_m)
        cls[st] = STEP
        cls[stair] = STAIR
        cls[k & (step > cfg.drop_m)] = DROP
        if stair.any():     # treads between the risers look steep to the plane fit: they are part of the stairs
            zone = _window_minmax(np.where(stair, 1.0, np.nan).astype(np.float32), hw)[1] > 0.5
            cls[(cls == STEEP) & zone] = STAIR
    cls[obs] = OBSTACLE
    return cls, step, slope


@dataclass
class TravGrid:
    origin_x: float
    origin_y: float
    res: float
    cls: np.ndarray
    floor_z: np.ndarray
    obs_n: np.ndarray
    carve_n: np.ndarray
    slope_deg: np.ndarray
    step_m: np.ndarray
    level_z: float = float("nan")
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.cls.shape

    def world_to_cell(self, x, y):
        return (int(math.floor((x - self.origin_x) / self.res)), int(math.floor((y - self.origin_y) / self.res)))

    def cell_to_world(self, ix, iy):
        return (self.origin_x + (ix + 0.5) * self.res, self.origin_y + (iy + 0.5) * self.res)

    def in_bounds(self, ix, iy):
        return 0 <= ix < self.cls.shape[1] and 0 <= iy < self.cls.shape[0]

    def class_at(self, x, y):
        ix, iy = self.world_to_cell(x, y)
        return int(self.cls[iy, ix]) if self.in_bounds(ix, iy) else UNKNOWN

    def floor_z_at(self, x, y):
        ix, iy = self.world_to_cell(x, y)
        return float(self.floor_z[iy, ix]) if self.in_bounds(ix, iy) else float("nan")

    def summary(self):
        counts = {CLASS_NAMES[i]: int((self.cls == i).sum()) for i in range(len(CLASS_NAMES))}
        return {"origin": [self.origin_x, self.origin_y], "res": self.res, "w": self.cls.shape[1], "h": self.cls.shape[0],
                "counts": counts, "level_z": None if not np.isfinite(self.level_z) else float(self.level_z), "meta": self.meta}

    def save(self, path):
        np.savez_compressed(path, version=np.int32(1), origin=np.array([self.origin_x, self.origin_y, self.res]), cls=self.cls,
                            floor_z=self.floor_z, obs_n=self.obs_n, carve_n=self.carve_n, slope_deg=self.slope_deg,
                            step_m=self.step_m, level_z=np.float64(self.level_z), meta=np.array(json.dumps(self.meta)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            if int(d["version"]) != 1:
                raise ValueError("unsupported TravGrid version")
            o = d["origin"]
            return cls(float(o[0]), float(o[1]), float(o[2]), d["cls"], d["floor_z"], d["obs_n"], d["carve_n"], d["slope_deg"],
                       d["step_m"], float(d["level_z"]), json.loads(str(d["meta"])))

    def pack(self, decimate: int = 2) -> bytes:
        d = max(1, int(decimate))
        c = self.cls[::d, ::d]
        z = np.where(np.isfinite(self.floor_z[::d, ::d]), np.round(self.floor_z[::d, ::d] * 1000), -32768)
        z = np.clip(z, -32768, 32767).astype("<i2")
        h, w = c.shape
        return struct.pack("<4sfffII", b"TRV1", self.origin_x, self.origin_y, self.res * d, w, h) + c.astype(np.uint8).tobytes() + z.tobytes()
