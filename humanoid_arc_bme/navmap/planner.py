"""Global planner: clearance on the 0.05 m grid, A* on a 0.10 m stride, string pulling, narrow-passage vertices, leg rules."""
from __future__ import annotations
import heapq
import math
import time
from dataclasses import dataclass, field
import numpy as np
from .config import NavMapConfig
from .trav import _shift, TravGrid, UNKNOWN, FLOOR, OBSTACLE, CARVED, RAMP, STEP, STAIR, DROP, RAISED, STEEP

_REASON = {
    "goal_outside_map": "the goal is outside the map",
    "goal_wall": "the goal is on a wall or furniture",
    "goal_raised": "the goal is on a raised surface (table top / shelf), not on the floor",
    "goal_unseen_unknown": "the floor there was never seen (unknown space)",
    "goal_carved_refused": "the floor there was never seen and the policy refuses unseen floor",
    "goal_stairs": "stairs: refused",
    "goal_step": "a step / kerb: refused",
    "goal_drop": "a drop or floor edge: refused",
    "goal_ramp_refused": "a ramp: refused for this map (allow_ramps is off)",
    "goal_steep": "a slope steeper than allowed: refused",
    "goal_too_close": "too close to obstacles for the 0.30 m body",
    "goal_other_level": "a different level than the clicked height",
}
_CLASS_CODE = {OBSTACLE: "goal_wall", RAISED: "goal_raised", UNKNOWN: "goal_unseen_unknown", STAIR: "goal_stairs", STEP: "goal_step",
               DROP: "goal_drop", STEEP: "goal_steep"}


@dataclass
class Leg:
    a: tuple
    b: tuple
    length_m: float
    heading: float
    kind: str = "normal"   # normal | passage | approach


@dataclass
class PlanResult:
    ok: bool
    reason: str
    code: str
    goal_xy: tuple | None = None
    waypoints: list = field(default_factory=list)
    dense: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    length_m: float = 0.0
    legs: list = field(default_factory=list)
    carved_fraction: float = 0.0
    min_clearance_m: float = float("nan")
    narrow: list = field(default_factory=list)
    vertex_turn_clearance_m: list = field(default_factory=list)
    snapped_m: float = 0.0
    t_ms: float = 0.0
    expansions: int = 0

    def to_dict(self):
        return {"ok": self.ok, "reason": self.reason, "code": self.code, "goal_xy": self.goal_xy, "waypoints": [list(map(float, w)) for w in self.waypoints],
                "length_m": float(self.length_m), "legs": [{"a": list(l.a), "b": list(l.b), "length_m": l.length_m, "heading": l.heading, "kind": l.kind} for l in self.legs],
                "carved_fraction": float(self.carved_fraction), "min_clearance_m": None if not np.isfinite(self.min_clearance_m) else float(self.min_clearance_m),
                "narrow": self.narrow, "vertex_turn_clearance_m": [float(v) for v in self.vertex_turn_clearance_m], "snapped_m": float(self.snapped_m),
                "t_ms": float(self.t_ms), "dense": np.round(self.dense, 3).tolist()}


def _fail(code, reason=None, **kw):
    return PlanResult(False, reason or _REASON.get(code, code), code, **kw)


def edt_clip(lethal: np.ndarray, rcells: int) -> np.ndarray:
    """Exact Euclidean distance (cells) from each cell centre to the nearest lethal cell centre, clipped at rcells (value rcells+1 = far).
    Outside the array counts as lethal. Separable: horizontal nearest within the row, then vertical combine."""
    H, W = lethal.shape
    R = rcells
    P = np.pad(lethal, R, constant_values=True)
    big = np.float32((R + 1) ** 2)
    g = np.full(P.shape, big, np.float32)
    for dx in range(-R, R + 1):
        sh = np.full(P.shape, False)
        if dx >= 0:
            sh[:, :P.shape[1] - dx] = P[:, dx:]
        else:
            sh[:, -dx:] = P[:, :P.shape[1] + dx]
        np.minimum(g, np.where(sh, np.float32(dx * dx), big), out=g)
    d2 = np.full(P.shape, big, np.float32)
    for dy in range(-R, R + 1):
        sh = np.full(P.shape, big, np.float32)
        if dy >= 0:
            sh[:P.shape[0] - dy] = g[dy:]
        else:
            sh[-dy:] = g[:P.shape[0] + dy]
        np.minimum(d2, sh + np.float32(dy * dy), out=d2)
    return np.sqrt(d2[R:R + H, R:R + W])


class Planner:
    def __init__(self, trav: TravGrid, cfg: NavMapConfig | None = None):
        self.trav = trav
        self.cfg = cfg or NavMapConfig()
        c = self.cfg
        if abs(trav.res - c.resolution) > 1e-9:
            c = NavMapConfig.from_dict({**c.to_dict(), "resolution": trav.res})
            self.cfg = c
        self.res = trav.res
        self.rcells = int(math.ceil(c.soft_radius / self.res)) + 2
        self.allowed = self._allowed(trav.cls)
        self.peak, self.fringe, self.soft = self._soft_occupancy()
        self._base = self._build(self.allowed)

    # ------------------------------------------------------------------ grids
    def _allowed(self, cls):
        c = self.cfg
        a = cls == FLOOR
        if c.floor_policy == "carved_ok":
            a |= cls == CARVED
        if c.allow_ramps:
            a |= cls == RAMP
        return a

    def _soft_occupancy(self):
        """Obstacle likelihood from the hit counts. A blurred wall edge (hit counts tapering off over a few cells) thresholds to an
        obstacle band wider than the wall; the true edge is where the count crosses half the local peak. Returns (peak, fringe, soft):
        fringe = obstacle cells below edge_rel x local peak (not lethal), soft in [0, 1] = occupancy used for sub-cell edge location."""
        c, tr = self.cfg, self.trav
        obs = tr.cls == OBSTACLE
        n = np.where(obs, tr.obs_n, 0).astype(np.float32)
        w = int(math.ceil(c.edge_window_m / self.res))
        peak = n
        for ax in (0, 1):                      # separable square max filter
            acc = peak
            for k in range(1, w + 1):
                acc = np.maximum(acc, np.maximum(_shift(peak, k if ax == 0 else 0, k if ax == 1 else 0, 0.0),
                                                 _shift(peak, -k if ax == 0 else 0, -k if ax == 1 else 0, 0.0)))
            peak = acc
        fringe = obs & (n < c.edge_rel * peak) if c.edge_rel > 0 else np.zeros_like(obs)
        soft = np.where(obs, n / np.maximum(peak, 1e-6), 0.0).astype(np.float32)
        soft = np.where(self.allowed, 0.0, np.where(obs, soft, 1.0)).astype(np.float32)   # other non-allowed classes are hard
        return peak, fringe, soft

    def _build(self, allowed, extra_lethal=None):
        c = self.cfg
        lethal = ~allowed & ~self.fringe
        if extra_lethal is not None:
            lethal = lethal | extra_lethal
        d = np.maximum(edt_clip(lethal, self.rcells) * self.res - 0.5 * self.res, 0.0).astype(np.float32)
        free = (d >= c.r_lethal) & ~lethal
        core = d >= c.r_lethal + c.min_clear_band_m / 2
        n = int(round(c.min_clear_band_m / 2 / self.res + 0.5))
        dil = np.zeros_like(core)
        for dy in range(-n, n + 1):
            for dx in range(-n, n + 1):
                if math.hypot(dx, dy) * self.res <= c.min_clear_band_m / 2 + 0.01:
                    dil |= _shift(core, dy, dx, False)
        passable = free & dil
        cls = self.trav.cls
        cbase = np.ones(cls.shape, np.float32)
        cbase[cls == CARVED] = c.carved_cost
        cbase[cls == RAMP] = 3.0
        soft = np.clip((c.soft_radius - d) / max(c.soft_radius - c.r_lethal, 1e-6), 0, None)
        cost = (cbase + c.soft_gain * soft * soft).astype(np.float32)
        return {"d": d, "free": free, "passable": passable, "lethal": lethal, "cost": cost, "ccost": cbase}

    # ------------------------------------------------------------------ queries
    def _cell(self, x, y):
        return self.trav.world_to_cell(x, y)

    def clearance_at(self, x, y) -> float:
        ix, iy = self._cell(x, y)
        if not self.trav.in_bounds(ix, iy):
            return 0.0
        return float(min(self._base["d"][iy, ix], 1.0))

    def free_at(self, x, y) -> bool:
        ix, iy = self._cell(x, y)
        return bool(self.trav.in_bounds(ix, iy) and self._base["passable"][iy, ix])

    def segment_free(self, p, q) -> bool:
        """the straight piece p->q (gmap) stays on passable cells (clearance already applied)."""
        return self._los(p, q, self._base["passable"])

    def turn_ok(self, x, y, radius=0.30):
        cl = self.clearance_at(x, y)
        return (cl >= radius, cl)

    # ------------------------------------------------------------------ plan
    def plan(self, start_xy, goal_xyz, dynamic_lethal_xy=None, dynamic_radius=0.15, start_yaw=None, min_leg_m=None) -> PlanResult:
        t0 = time.perf_counter()
        self._min_leg = self.cfg.min_leg_m if min_leg_m is None else float(min_leg_m)
        r = self._plan(start_xy, goal_xyz, dynamic_lethal_xy, dynamic_radius)
        r.t_ms = (time.perf_counter() - t0) * 1e3
        return r

    def _paint(self, pts, rad):
        H, W = self.trav.cls.shape
        m = np.zeros((H, W), bool)
        n = int(math.ceil(rad / self.res))
        for x, y in np.asarray(pts, float).reshape(-1, 2):
            ix, iy = self._cell(x, y)
            for dy in range(-n, n + 1):
                for dx in range(-n, n + 1):
                    if math.hypot(dx, dy) * self.res <= rad and self.trav.in_bounds(ix + dx, iy + dy):
                        m[iy + dy, ix + dx] = True
        return m

    def _snap(self, mask, ix, iy, max_m, zref=None):
        """nearest True cell of mask within max_m (cells), same floor level as zref (if given); -> (ix, iy, dist_m) or None."""
        n = int(math.ceil(max_m / self.res))
        H, W = mask.shape
        y0, y1, x0, x1 = max(0, iy - n), min(H, iy + n + 1), max(0, ix - n), min(W, ix + n + 1)
        if y0 >= y1 or x0 >= x1:
            return None
        sub = mask[y0:y1, x0:x1].copy()
        if zref is not None:
            fz = self.trav.floor_z[y0:y1, x0:x1]
            sub &= ~np.isfinite(fz) | (np.abs(fz - zref) <= self.cfg.goal_z_tol)
        ys, xs = np.nonzero(sub)
        if len(ys) == 0:
            return None
        d = np.hypot(ys + y0 - iy, xs + x0 - ix)
        k = int(np.argmin(d))
        if d[k] * self.res > max_m + 1e-9:
            return None
        return (int(xs[k] + x0), int(ys[k] + y0), float(d[k] * self.res))

    def _plan(self, start_xy, goal_xyz, dyn, dyn_r) -> PlanResult:
        c, tr = self.cfg, self.trav
        sx, sy = float(start_xy[0]), float(start_xy[1])
        gx, gy = float(goal_xyz[0]), float(goal_xyz[1])
        gz = float(goal_xyz[2]) if len(goal_xyz) > 2 and goal_xyz[2] is not None else None
        base = self._base
        if dyn is not None and len(np.asarray(dyn).reshape(-1, 2)):
            base = self._build(self.allowed, self._paint(dyn, dyn_r))
        passable, d = base["passable"], base["d"]
        # ---- goal validation
        gi = self._cell(gx, gy)
        if not tr.in_bounds(*gi):
            return _fail("goal_outside_map")
        gc = int(tr.cls[gi[1], gi[0]])
        fzg = float(tr.floor_z[gi[1], gi[0]])
        if gc in _CLASS_CODE:
            return _fail(_CLASS_CODE[gc])
        if gc == CARVED and c.floor_policy != "carved_ok":
            return _fail("goal_carved_refused")
        if gc == RAMP and not c.allow_ramps:
            return _fail("goal_ramp_refused")
        if gz is not None and np.isfinite(fzg) and abs(gz - fzg) > c.goal_z_tol:
            return _fail("goal_other_level")
        if base["lethal"][gi[1], gi[0]]:
            return _fail("goal_unseen_unknown")
        snap = self._snap(passable, gi[0], gi[1], c.goal_snap_m, zref=fzg if np.isfinite(fzg) else None)
        if snap is None:
            return _fail("goal_too_close")
        goal_cell, snapped_m = (snap[0], snap[1]), snap[2]
        goal_pt = tr.cell_to_world(*goal_cell) if snapped_m > 0 else (gx, gy)
        # ---- start
        si = self._cell(sx, sy)
        if not tr.in_bounds(*si):
            return _fail("start_outside_map", "the robot is outside the map")
        ssnap = self._snap(passable, si[0], si[1], c.start_snap_m)
        if ssnap is None:
            return _fail("start_blocked", "move the robot at least 0.3 m away from obstacles (no clear start cell within 0.4 m)")
        start_cell = (ssnap[0], ssnap[1])
        start_pt = (sx, sy) if ssnap[2] == 0 else tr.cell_to_world(*start_cell)
        # ---- A*
        path, nexp, status = self._astar(passable, d, start_cell, goal_cell, base["cost"])
        if path is None:
            return self._diagnose(base, start_cell, goal_cell, status, nexp, snapped_m)
        dense = np.array([start_pt] + [tr.cell_to_world(i, j) for i, j in path[1:-1]] + [goal_pt], float)
        if ssnap[2] > 0:
            dense = np.vstack([[sx, sy], dense])
        return self._finish(dense, base, snapped_m, nexp, approach=ssnap[2] > 0, goal_pt=goal_pt)

    # ------------------------------------------------------------------ A*
    def _astar(self, passable, d, a, b, cost=None):
        c, s = self.cfg, self.cfg.plan_stride
        H, W = passable.shape
        hc, wc = (H + s - 1) // s, (W + s - 1) // s
        pas = np.zeros((hc + 2, wc + 2), bool)
        pas[1:-1, 1:-1] = passable[::s, ::s]
        # make sure endpoints are usable on the coarse grid
        ca = (a[0] // s + 1, a[1] // s + 1)
        cb = (b[0] // s + 1, b[1] // s + 1)
        for q in (ca, cb):
            if not pas[q[1], q[0]]:
                cand = None
                for rr in (1, 2):
                    for dy in range(-rr, rr + 1):
                        for dx in range(-rr, rr + 1):
                            yy, xx = q[1] + dy, q[0] + dx
                            if 0 < yy <= hc and 0 < xx <= wc and pas[yy, xx]:
                                dd = math.hypot(dx, dy)
                                if cand is None or dd < cand[0]:
                                    cand = (dd, xx, yy)
                    if cand:
                        break
                if cand is None:
                    pas[q[1], q[0]] = True   # the fine cell is passable; accept the coarse node
                else:
                    if q is ca:
                        ca = (cand[1], cand[2])
                    else:
                        cb = (cand[1], cand[2])
        if cost is None:
            cost = self._base["cost"]
        cc = np.ones((hc + 2, wc + 2), np.float64)
        cc[1:-1, 1:-1] = cost[::s, ::s]
        W2 = wc + 2
        pf, cf = pas.ravel().tolist(), cc.ravel().tolist()
        step = self.res * s
        nb = [(-W2 - 1, 1.41421356, -W2, -1), (-W2, 1.0, 0, 0), (-W2 + 1, 1.41421356, -W2, 1), (-1, 1.0, 0, 0), (1, 1.0, 0, 0),
              (W2 - 1, 1.41421356, W2, -1), (W2, 1.0, 0, 0), (W2 + 1, 1.41421356, W2, 1)]
        start, goal = ca[1] * W2 + ca[0], cb[1] * W2 + cb[0]
        gxy = (goal % W2, goal // W2)
        def h(n):
            dx, dy = abs(n % W2 - gxy[0]), abs(n // W2 - gxy[1])
            return step * (max(dx, dy) + 0.41421356 * min(dx, dy))
        INF = float("inf")
        g = {start: 0.0}
        parent = {start: -1}
        heap = [(h(start), start)]
        closed = set()
        nexp = 0
        hp, hpush = heapq.heappop, heapq.heappush
        while heap:
            _, n = hp(heap)
            if n in closed:
                continue
            if n == goal:
                out = []
                while n != -1:
                    out.append((n % W2 - 1, n // W2 - 1))
                    n = parent[n]
                out.reverse()
                return [(min(i * s, W - 1), min(j * s, H - 1)) for i, j in out], nexp, "ok"
            closed.add(n)
            nexp += 1
            if nexp > c.max_expansions:
                return None, nexp, "budget"
            gn, cn = g[n], cf[n]
            for off, ln, o1, o2 in nb:
                m = n + off
                if not pf[m] or m in closed:
                    continue
                if ln > 1.1:  # diagonal: both orthogonal neighbours must be passable (no corner cutting)
                    ox = 1 if off in (-W2 + 1, W2 + 1) else -1
                    oy = -W2 if off in (-W2 - 1, -W2 + 1) else W2
                    if not (pf[n + ox] and pf[n + oy]):
                        continue
                ng = gn + step * ln * 0.5 * (cn + cf[m])
                if ng < g.get(m, INF):
                    g[m] = ng
                    parent[m] = n
                    hpush(heap, (ng + h(m), m))
        return None, nexp, "nopath"

    # ------------------------------------------------------------------ no-path diagnosis
    def _diagnose(self, base, a, b, status, nexp, snapped_m):
        c = self.cfg
        if status == "budget":
            return _fail("budget", "no path found in budget", expansions=nexp)
        # relax: only r_lethal (no band rule)
        relaxed = base["free"]
        p2, _, st2 = self._astar(relaxed, base["d"], a, b, base["cost"])
        if p2 is not None:
            dm = min(float(base["d"][j, i]) for i, j in p2)
            need = 2 * c.r_lethal + c.min_clear_band_m
            return _fail("narrow_passage", f"narrow passage: about {2 * dm:.2f} m wide, the body needs at least {need:.2f} m "
                                          f"(2 x {c.r_lethal:.2f} m clearance + {c.min_clear_band_m:.2f} m)", expansions=nexp)
        allowed = ~base["lethal"]
        p3, _, st3 = self._astar(allowed, base["d"], a, b, base["cost"])
        if p3 is not None:
            return _fail("narrow_passage", f"narrow passage: every route is narrower than 2 x {c.r_lethal:.2f} m", expansions=nexp)
        return _fail("no_path", "no path: the goal is not connected to the robot over traversable floor (walls, steps, drops or unknown space in the way)",
                     expansions=nexp)

    # ------------------------------------------------------------------ post-processing
    def _los(self, p, q, mask):
        n = max(2, int(math.ceil(math.dist(p, q) / (self.res * 0.5))) + 1)
        t = np.linspace(0, 1, n)
        x = p[0] + (q[0] - p[0]) * t
        y = p[1] + (q[1] - p[1]) * t
        ix = np.floor((x - self.trav.origin_x) / self.res).astype(int)
        iy = np.floor((y - self.trav.origin_y) / self.res).astype(int)
        H, W = mask.shape
        if ((ix < 0) | (ix >= W) | (iy < 0) | (iy >= H)).any():
            return False
        return bool(mask[iy, ix].all())

    def _seg_cost(self, p, q, cost):
        L = math.dist(p, q)
        n = max(2, int(math.ceil(L / (self.res * 0.5))) + 1)
        t = np.linspace(0, 1, n)
        ix = np.clip(np.floor((p[0] + (q[0] - p[0]) * t - self.trav.origin_x) / self.res).astype(int), 0, cost.shape[1] - 1)
        iy = np.clip(np.floor((p[1] + (q[1] - p[1]) * t - self.trav.origin_y) / self.res).astype(int), 0, cost.shape[0] - 1)
        return float(cost[iy, ix].mean()) * L

    def _shortcut_ok(self, p, q, poly_cls, poly_tot, base):
        """p->q replaces a polyline of class cost poly_cls and total cost poly_tot: the class cost (unseen / ramp floor) may not grow (2 %),
        the soft clearance cost may grow by 50 % (a straight leg through a gentle bend)."""
        return (self._seg_cost(p, q, base["ccost"]) <= 1.02 * poly_cls + 1e-9) and (self._seg_cost(p, q, base["cost"]) <= 1.5 * poly_tot + 1e-9)

    def _pull(self, pts, mask, base=None):
        """greedy string pulling with line of sight; with `base`, shortcuts must also pass _shortcut_ok (a long seen detour is not cut back
        through unseen floor)."""
        if len(pts) <= 2:
            return list(range(len(pts)))
        cc, ct = [0.0], [0.0]
        if base is not None:
            for a, b in zip(pts[:-1], pts[1:]):
                cc.append(cc[-1] + self._seg_cost(a, b, base["ccost"]))
                ct.append(ct[-1] + self._seg_cost(a, b, base["cost"]))
        keep, cur, last = [0], 0, len(pts) - 1
        while cur < last:
            j = last
            while j > cur + 1:
                if self._los(pts[cur], pts[j], mask) and (base is None or self._shortcut_ok(pts[cur], pts[j], cc[j] - cc[cur], ct[j] - ct[cur], base)):
                    break
                j -= 1
            keep.append(j)
            cur = j
        return keep

    def _finish(self, dense, base, snapped_m, nexp, approach, goal_pt):
        c = self.cfg
        d, passable = base["d"], base["passable"]
        dcl = np.array([self._d_at(d, p) for p in dense])
        seg = np.hypot(*np.diff(dense, axis=0).T) if len(dense) > 1 else np.zeros(0)
        arc = np.concatenate([[0.0], np.cumsum(seg)])
        # ---- narrow passages along the dense path
        narrow = []
        nm = dcl < c.narrow_clear_m
        idx = np.flatnonzero(nm)
        runs = []
        for i in idx:
            if runs and i - runs[-1][1] <= 3:
                runs[-1][1] = i
            else:
                runs.append([i, i])
        anchors = []
        lethal = base["lethal"]
        for i0, i1 in runs:
            im = i0 + int(np.argmin(dcl[i0:i1 + 1]))
            ta, tb = dense[max(im - 3, 0)], dense[min(im + 3, len(dense) - 1)]
            u = tb - ta
            if np.hypot(*u) < 1e-6:
                continue
            u = u / np.hypot(*u)
            nrm = np.array([-u[1], u[0]])
            gap = self._gap_width(dense[im], u, base)
            if gap is None:                     # open on one side: a corner, not a passage
                continue
            width, cpt, u = gap
            nrm = np.array([-u[1], u[0]])
            hl = 0.5 * float(np.linalg.norm(dense[i1] - dense[i0]))
            off = hl + c.narrow_standoff_m
            A, B = cpt - u * off, cpt + u * off
            ok = self._los(A, B, passable) and self._pt_ok(passable, A) and self._pt_ok(passable, B)
            if not ok:   # fall back: points on the dense path at +-standoff arc length
                a0 = max(arc[i0] - c.narrow_standoff_m, 0.0); a1 = min(arc[i1] + c.narrow_standoff_m, arc[-1])
                A = np.array([np.interp(a0, arc, dense[:, 0]), np.interp(a0, arc, dense[:, 1])])
                B = np.array([np.interp(a1, arc, dense[:, 0]), np.interp(a1, arc, dense[:, 1])])
                if not (self._pt_ok(passable, A) and self._pt_ok(passable, B) and self._los(A, B, passable)):
                    continue
            narrow.append({"centre": [float(cpt[0]), float(cpt[1])], "width_m": float(width), "A": [float(A[0]), float(A[1])], "B": [float(B[0]), float(B[1])]})
            anchors.append((i0, i1, A, B))
        # ---- polyline with forced anchors, then string pulling in sections
        pts = [tuple(p) for p in dense]
        verts = [pts[0]]
        cur_start, p = pts[0], 1
        for (i0, i1, A, B) in anchors:
            ia = max(int(np.searchsorted(arc, self._arc_of(dense, arc, A))), p)
            ib = max(int(np.searchsorted(arc, self._arc_of(dense, arc, B))), ia)
            seq = [cur_start] + pts[p:ia] + [tuple(A)]
            keepi = self._pull(seq, passable, base)
            verts.extend(seq[k] for k in keepi[1:])
            verts.append(tuple(B))
            cur_start, p = tuple(B), ib + 1
        seq = [cur_start] + pts[p:]
        if len(seq) > 1:
            keepi = self._pull(seq, passable, base)
            verts.extend(seq[k] for k in keepi[1:])
        elif math.dist(cur_start, pts[-1]) > 1e-6:
            verts.append(pts[-1])
        # clean duplicates
        clean = [verts[0]]
        for v in verts[1:]:
            if math.dist(v, clean[-1]) > 1e-6:
                clean.append(v)
        # remap passage markers by position
        pa = {tuple(round(x, 6) for x in n["A"]) for n in narrow}
        pb = {tuple(round(x, 6) for x in n["B"]) for n in narrow}
        verts = clean
        if math.dist(verts[-1], goal_pt) > 1e-3:
            verts.append((float(goal_pt[0]), float(goal_pt[1])))
        # ---- merge short legs (never drop passage anchors or the goal)
        def is_forced(v):
            r = tuple(round(x, 6) for x in v)
            return r in pa or r in pb
        changed = True
        while changed and len(verts) > 2:
            changed = False
            for i in range(1, len(verts)):
                if math.dist(verts[i - 1], verts[i]) < self._min_leg:
                    # candidates to drop: vertex i (if not goal/forced) else vertex i-1 (if not start/forced)
                    for k in ((i,) if i < len(verts) - 1 else ()) + ((i - 1,) if i - 1 > 0 else ()):
                        if is_forced(verts[k]):
                            continue
                        if self._los(verts[k - 1], verts[k + 1], passable) and self._shortcut_ok(
                                verts[k - 1], verts[k + 1], self._seg_cost(verts[k - 1], verts[k], base["ccost"]) + self._seg_cost(verts[k], verts[k + 1], base["ccost"]),
                                self._seg_cost(verts[k - 1], verts[k], base["cost"]) + self._seg_cost(verts[k], verts[k + 1], base["cost"]), base):
                            del verts[k]
                            changed = True
                            break
                    if changed:
                        break
        # ---- legs
        legs = []
        for i in range(1, len(verts)):
            a, b = verts[i - 1], verts[i]
            kind = "normal"
            if tuple(round(x, 6) for x in a) in pa and tuple(round(x, 6) for x in b) in pb:
                kind = "passage"
            elif i == 1 and approach:
                kind = "approach"
            legs.append(Leg((float(a[0]), float(a[1])), (float(b[0]), float(b[1])), math.dist(a, b), math.atan2(b[1] - a[1], b[0] - a[0]), kind))
        wps = [l.b for l in legs]
        length = sum(l.length_m for l in legs)
        # path quality along legs
        carved = tot = 0.0
        mincl = float("inf")
        for l in legs:
            n = max(2, int(l.length_m / 0.05) + 1)
            xs = np.linspace(l.a[0], l.b[0], n); ys = np.linspace(l.a[1], l.b[1], n)
            for x, y in zip(xs, ys):
                mincl = min(mincl, self._d_at(d, (x, y)))
            ix = np.floor((xs - self.trav.origin_x) / self.res).astype(int); iy = np.floor((ys - self.trav.origin_y) / self.res).astype(int)
            ok = (ix >= 0) & (ix < d.shape[1]) & (iy >= 0) & (iy < d.shape[0])
            carved += float((self.trav.cls[iy[ok], ix[ok]] == CARVED).mean()) * l.length_m if ok.any() else 0.0
            tot += l.length_m
        vtc = [self._d_at(d, v) for v in verts]
        return PlanResult(True, "ok", "ok", goal_xy=(float(goal_pt[0]), float(goal_pt[1])), waypoints=wps, dense=dense, length_m=length, legs=legs,
                          carved_fraction=carved / tot if tot > 0 else 0.0, min_clearance_m=mincl, narrow=narrow, vertex_turn_clearance_m=vtc,
                          snapped_m=snapped_m, expansions=nexp)

    def _soft_at(self, soft, x, y):
        """bilinear sample of a cell-centred field at world points (outside the map = 1)."""
        H, W = soft.shape
        fx = (np.asarray(x) - self.trav.origin_x) / self.res - 0.5
        fy = (np.asarray(y) - self.trav.origin_y) / self.res - 0.5
        i0, j0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
        tx, ty = fx - i0, fy - j0
        P = np.pad(soft, 1, constant_values=1.0)
        def g(j, i):
            return P[np.clip(j + 1, 0, H + 1), np.clip(i + 1, 0, W + 1)]
        return (g(j0, i0) * (1 - tx) * (1 - ty) + g(j0, i0 + 1) * tx * (1 - ty) + g(j0 + 1, i0) * (1 - tx) * ty + g(j0 + 1, i0 + 1) * tx * ty)

    def _edge_dist(self, soft, p, u, maxd, step=0.01):
        """distance from p along u to where the obstacle likelihood crosses 0.5 (linear sub-cell interpolation), None if not within maxd."""
        t = np.arange(0.0, maxd + 1e-9, step)
        v = self._soft_at(soft, p[0] + u[0] * t, p[1] + u[1] * t)
        k = np.flatnonzero(v >= 0.5)
        if not len(k):
            return None
        k = int(k[0])
        if k == 0:
            return 0.0
        return float(t[k - 1] + step * (0.5 - v[k - 1]) / max(v[k] - v[k - 1], 1e-9))

    def _gap_width(self, p, u, base, maxd=0.6):
        """Clear width of a passage at p (a path point, u = rough travel direction): the perpendicular is chosen as the direction (within
        +-30 deg) of the narrowest crossing, then the width is the MEDIAN over scan lines +-gap_scan_half_m along the passage axis, each between
        the sub-cell obstacle edges. Returns (width, medial point, axis) or None when one side is open (a corner)."""
        soft = self.soft
        p = np.asarray(p, float)
        nrm0 = np.array([-u[1], u[0]])
        best = None
        for deg in np.arange(-30, 31, 5):
            a = math.radians(deg)
            n = np.array([nrm0[0] * math.cos(a) - nrm0[1] * math.sin(a), nrm0[0] * math.sin(a) + nrm0[1] * math.cos(a)])
            dl, dr = self._edge_dist(soft, p, n, maxd), self._edge_dist(soft, p, -n, maxd)
            if dl is None or dr is None:
                continue
            if best is None or dl + dr < best[0] - 1e-9:
                best = (dl + dr, n, dl, dr)
        if best is None:
            return None
        _, n, dl, dr = best
        axis = np.array([n[1], -n[0]])
        if np.dot(axis, u) < 0:
            axis = -axis
        c0 = p + n * (dl - dr) / 2
        ws, cs = [], []
        for s in np.arange(-self.cfg.gap_scan_half_m, self.cfg.gap_scan_half_m + 1e-9, self.res):
            q = c0 + axis * s
            l, r = self._edge_dist(soft, q, n, maxd), self._edge_dist(soft, q, -n, maxd)
            if l is None or r is None or l == 0.0 or r == 0.0:
                continue
            ws.append(l + r); cs.append(q + n * (l - r) / 2)
        if not ws:
            return dl + dr, c0, axis
        if len(ws) >= 3:        # the outermost lines sit on the door faces / jamb ends, where the field is half cell: use the straight part only
            ws, cs = ws[1:-1], cs[1:-1]
        k = int(np.argsort(ws)[len(ws) // 2])
        return float(np.median(ws)), np.asarray(cs[k]), axis

    def _pt_ok(self, mask, p):
        ix, iy = self._cell(p[0], p[1])
        return bool(self.trav.in_bounds(ix, iy) and mask[iy, ix])

    def _ray(self, lethal, p, u, maxd):
        """distance from p along u to the first lethal cell edge (cell-centre sampling at res/2), None if none within maxd."""
        t = np.arange(0.0, maxd + 1e-9, self.res * 0.5)
        x, y = p[0] + u[0] * t, p[1] + u[1] * t
        ix = np.floor((x - self.trav.origin_x) / self.res).astype(int)
        iy = np.floor((y - self.trav.origin_y) / self.res).astype(int)
        H, W = lethal.shape
        inb = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        hit = ~inb
        hit[inb] = lethal[iy[inb], ix[inb]]
        k = np.flatnonzero(hit)
        return float(t[k[0]]) if len(k) else None

    @staticmethod
    def _arc_of(dense, arc, p):
        d = np.hypot(dense[:, 0] - p[0], dense[:, 1] - p[1])
        return float(arc[int(np.argmin(d))])

    def _d_at(self, d, p):
        ix, iy = self._cell(p[0], p[1])
        if not self.trav.in_bounds(ix, iy):
            return 0.0
        return float(d[iy, ix])
