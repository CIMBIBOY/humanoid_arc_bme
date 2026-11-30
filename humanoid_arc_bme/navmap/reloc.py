"""Scan-to-map relocalisation: correlative search on an obstacle likelihood field, multi-resolution refinement, ambiguity refusal.
numpy only. Output is a fixed T_gmap_odom (MapOdomTransform); nothing here moves the robot's own pose."""
from __future__ import annotations
import math
import time
from dataclasses import dataclass
import numpy as np
from .config import NavMapConfig
from .planner import edt_clip
from .routes import MapOdomTransform, wrap
from .trav import TravGrid, OBSTACLE


@dataclass
class RelocResult:
    accepted: bool
    T: MapOdomTransform | None
    reason: str
    inlier_ratio: float = 0.0
    score_ratio: float = 0.0
    rms: float = float("nan")
    correction: tuple = (0.0, 0.0, 0.0)   # accepted T relative to the guess (dx, dy, dyaw)
    t_ms: float = 0.0


@dataclass
class TrackResult:
    status: str                       # ok | ignore | apply_next | lost
    T_new: MapOdomTransform | None
    dxy: float = 0.0
    dyaw_deg: float = 0.0
    inlier_ratio: float = 0.0


def guess_from_click(click_gmap, robot_pose_odom) -> MapOdomTransform:
    return MapOdomTransform.from_poses(click_gmap, robot_pose_odom)


def scan_band_xy(points_odom, floor_z, lo=0.30, hi=1.80, max_pts=3000, res=0.05):
    p = np.asarray(points_odom, float).reshape(-1, 3)
    z = p[:, 2] - floor_z
    p = p[(z >= lo) & (z <= hi) & np.isfinite(p).all(1)]
    if not len(p):
        return np.zeros((0, 2))
    key = np.floor(p[:, :2] / res).astype(np.int64)
    _, idx = np.unique(key[:, 0] * 2_000_003 + key[:, 1], return_index=True)
    q = p[np.sort(idx), :2]
    if len(q) > max_pts:
        q = q[np.linspace(0, len(q) - 1, max_pts).astype(int)]
    return q


class Relocaliser:
    SIGMA = 0.05
    CLIP = 0.5
    MIN_INLIERS = 0.75     # stricter than the spec's 0.60: a wrong map with parallel walls reached 0.63 in tests; right maps give > 0.85

    def __init__(self, trav_or_map, cfg: NavMapConfig | None = None):
        trav = trav_or_map if isinstance(trav_or_map, TravGrid) else trav_or_map.to_trav()
        self.cfg = cfg or NavMapConfig()
        self.trav = trav
        obs = trav.cls == OBSTACLE
        self.n_obstacle = int(obs.sum())
        r = int(round(self.CLIP / trav.res))
        d = edt_clip(np.pad(obs, r), r)[r:-r, r:-r]   # pad so the grid border is not a wall
        d = np.minimum(d * trav.res, self.CLIP)
        if self.n_obstacle == 0:
            d[:] = self.CLIP
        self.d = d.astype(np.float32)
        self.field = np.exp(-(self.d ** 2) / (2 * self.SIGMA ** 2)).astype(np.float32)
        self.field[self.d >= self.CLIP - 1e-6] = 0.0
        self.pad = 0

    # ---- lookups (bilinear, outside = clip distance / zero score)
    def _bilin(self, grid, x, y, outside):
        t = self.trav
        fx = (x - t.origin_x) / t.res - 0.5
        fy = (y - t.origin_y) / t.res - 0.5
        x0 = np.floor(fx).astype(int); y0 = np.floor(fy).astype(int)
        ax = (fx - x0).astype(np.float32); ay = (fy - y0).astype(np.float32)
        H, W = grid.shape
        ok = (x0 >= 0) & (x0 < W - 1) & (y0 >= 0) & (y0 < H - 1)
        x0c = np.clip(x0, 0, W - 2); y0c = np.clip(y0, 0, H - 2)
        v = (grid[y0c, x0c] * (1 - ax) * (1 - ay) + grid[y0c, x0c + 1] * ax * (1 - ay) + grid[y0c + 1, x0c] * (1 - ax) * ay + grid[y0c + 1, x0c + 1] * ax * ay)
        return np.where(ok, v, outside)

    def _scores(self, pts, tx, ty, yaws):
        """score[yaw, ty, tx] mean field over points for every combination; tx, ty offsets arrays given as absolute translations."""
        out = np.zeros((len(yaws), len(ty), len(tx)), np.float32)
        TX, TY = np.meshgrid(tx, ty)
        for k, yw in enumerate(yaws):
            c, s = math.cos(yw), math.sin(yw)
            rx = pts[:, 0] * c - pts[:, 1] * s
            ry = pts[:, 0] * s + pts[:, 1] * c
            X = (TX.reshape(-1, 1) + rx[None, :]).ravel()
            Y = (TY.reshape(-1, 1) + ry[None, :]).ravel()
            f = self._bilin(self.field, X, Y, 0.0).reshape(len(ty) * len(tx), -1)
            out[k] = f.mean(axis=1).reshape(len(ty), len(tx))
        return out

    def _search(self, pts, g, wxy, wyaw, sxy, syaw):
        tx = g[0] + np.arange(-wxy, wxy + 1e-9, sxy)
        ty = g[1] + np.arange(-wxy, wxy + 1e-9, sxy)
        yaws = g[2] + np.radians(np.arange(-wyaw, wyaw + 1e-9, syaw))
        S = self._scores(pts, tx, ty, yaws)
        k, j, i = np.unravel_index(int(np.argmax(S)), S.shape)
        return S, (float(tx[i]), float(ty[j]), float(yaws[k])), (tx, ty, yaws, (k, j, i))

    def _refine(self, pts, best, levels):
        b = best
        for wxy, wyaw, sxy, syaw in levels:
            _, b, _ = self._search(pts, b, wxy, wyaw, sxy, syaw)
        return b

    def _score_at(self, pts, T):
        c, s = math.cos(T[2]), math.sin(T[2])
        return float(self._bilin(self.field, pts[:, 0] * c - pts[:, 1] * s + T[0], pts[:, 0] * s + pts[:, 1] * c + T[1], 0.0).mean())

    def _metrics(self, pts, T):
        c, s = math.cos(T[2]), math.sin(T[2])
        X = pts[:, 0] * c - pts[:, 1] * s + T[0]
        Y = pts[:, 0] * s + pts[:, 1] * c + T[1]
        d = self._bilin(self.d, X, Y, self.CLIP)
        inl = d <= 0.10
        return float(inl.mean()), float(np.sqrt(np.mean(d[inl] ** 2))) if inl.any() else float("nan")

    @staticmethod
    def _prep(scan_xy, max_pts):
        p = np.asarray(scan_xy, float).reshape(-1, 2)
        p = p[np.isfinite(p).all(1)]
        if len(p) > max_pts:
            p = p[np.linspace(0, len(p) - 1, max_pts).astype(int)]
        return p

    def relocalise(self, scan_xy_odom, guess: MapOdomTransform, window_xy: float = 1.0, window_yaw_deg: float = 30.0, robot_xy_odom=None) -> RelocResult:
        t0 = time.perf_counter()
        fin = lambda r: (setattr(r, "t_ms", (time.perf_counter() - t0) * 1e3), r)[1]
        try:
            if self.n_obstacle < 20:
                return fin(RelocResult(False, None, "the map has too few walls to localise against"))
            pts_all = self._prep(scan_xy_odom, 3000)
            if len(pts_all) < 30:
                return fin(RelocResult(False, None, "too few scan points (stand still for 3 s facing a wall-rich view)"))
            # search over the ROBOT's pose in the map (rotation about the robot, not about the odom origin): window and ambiguity are then
            # measured where the operator clicked. m = R(yaw) (p - o) + o_m
            o = np.asarray(robot_xy_odom if robot_xy_odom is not None else pts_all.mean(0), float)
            pts_all = pts_all - o
            pts = self._prep(pts_all, 500)
            cg, sg = math.cos(guess.yaw), math.sin(guess.yaw)
            g = (cg * o[0] - sg * o[1] + guess.x, sg * o[0] + cg * o[1] + guess.y, guess.yaw)
            back = lambda b: (b[0] - (math.cos(b[2]) * o[0] - math.sin(b[2]) * o[1]), b[1] - (math.sin(b[2]) * o[0] + math.cos(b[2]) * o[1]), b[2])
            S, best, (tx, ty, yaws, (k, j, i)) = self._search(pts, g, window_xy, window_yaw_deg, 0.10, 2.0)
            top = float(S[k, j, i])
            # ambiguity: best score at least 0.3 m / 10 deg away from the winner
            TX, TY = np.meshgrid(tx, ty)
            far = (np.hypot(TX - tx[i], TY - ty[j])[None] > 0.3) | (np.abs(np.degrees(yaws - yaws[k]))[:, None, None] > 10.0)
            levels = [(0.10, 2.0, 0.025, 0.5), (0.0375, 0.5, 0.0125, 0.125)]
            ratio = float("inf")
            b1 = self._refine(pts_all, best, levels)
            s1 = self._score_at(pts_all, b1)
            Sfar = np.where(far, S, 0.0)
            s2 = 0.0
            for _ in range(6):     # strongest distinct mode: candidates that refine back into the winner's basin are not a second mode
                k2, j2, i2 = np.unravel_index(int(np.argmax(Sfar)), Sfar.shape)
                if float(Sfar[k2, j2, i2]) <= 1e-9:
                    break
                b2 = self._refine(pts_all, (float(tx[i2]), float(ty[j2]), float(yaws[k2])), levels)
                if math.hypot(b2[0] - b1[0], b2[1] - b1[1]) > 0.3 or abs(math.degrees(wrap(b2[2] - b1[2]))) > 10.0:
                    s2 = max(s2, self._score_at(pts_all, b2))
                near2 = (np.hypot(TX - tx[i2], TY - ty[j2])[None] <= 0.3) & (np.abs(np.degrees(yaws - yaws[k2]))[:, None, None] <= 10.0)
                Sfar = np.where(near2, 0.0, Sfar)
            ratio = s1 / s2 if s2 > 1e-9 else float("inf")
            edge = (i in (0, len(tx) - 1) or j in (0, len(ty) - 1) or k in (0, len(yaws) - 1))
            b = b1
            inl, rms = self._metrics(pts_all, b)
            bt = back(b)
            T = MapOdomTransform(*bt)
            corr = (bt[0] - guess.x, bt[1] - guess.y, wrap(bt[2] - guess.yaw))
            r = RelocResult(False, None, "", inl, ratio, rms, corr)
            if edge:
                r.reason = "best match is at the edge of the search window (click closer to the true position)"
            elif inl < self.MIN_INLIERS:
                r.reason = f"scan does not match the map (inliers {inl:.2f} < {self.MIN_INLIERS:.2f}): wrong map or too little overlap"
            elif ratio < 1.25:
                r.reason = f"ambiguous: another place matches almost as well (score ratio {ratio:.2f} < 1.25); click closer or face a wall-rich view"
            else:
                r.accepted, r.T, r.reason = True, T, "ok"
            return fin(r)
        except Exception as e:   # never raise on bad data
            return fin(RelocResult(False, None, f"relocalisation failed: {type(e).__name__}: {e}"))

    def track(self, scan_xy_odom, current: MapOdomTransform) -> TrackResult:
        try:
            pts_all = self._prep(scan_xy_odom, 3000)
            if len(pts_all) < 30 or self.n_obstacle < 20:
                return TrackResult("lost", None)
            pts = self._prep(pts_all, 500)
            g = (current.x, current.y, current.yaw)
            _, best, _ = self._search(pts, g, 0.30, 5.0, 0.05, 1.0)
            b = self._refine(pts_all, best, [(0.05, 1.0, 0.0125, 0.25)])
            inl, _ = self._metrics(pts_all, b)
            dxy = math.hypot(b[0] - g[0], b[1] - g[1])
            dyaw = math.degrees(abs(wrap(b[2] - g[2])))
            if inl < 0.40:
                return TrackResult("lost", None, dxy, dyaw, inl)
            if dxy < 0.03 and dyaw < 1.0:
                return TrackResult("ignore", current, dxy, dyaw, inl)
            if dxy <= 0.30 and dyaw <= 5.0:
                return TrackResult("apply_next", MapOdomTransform(*b), dxy, dyaw, inl)
            return TrackResult("lost", None, dxy, dyaw, inl)
        except Exception:
            return TrackResult("lost", None)
