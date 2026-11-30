"""Local obstacle AVOIDANCE for the continuous path follower (numpy only; body frame x forward, y left, metres, seconds).

The obstacle stage (nav/obstacle_stage.py) can only stop. This layer steers BEFORE the stage's stop distance is reached: from the occupied
cost-map cells ahead it picks the free side with the smaller detour and returns a bounded heading bias (rad, + = left) for the pure-pursuit
follower (executor._p_path). The planned path stays the reference: the follower's carrot logic pulls the robot back to the line once the
cells are no longer in the look-ahead corridor, and the bias decays by a rate limit.

v2 (2026-11-29, after the Isaac p21 run where the v1 side choice flipped sign on a box centred on the line): the side is LATCHED. It is chosen
once, when the obstacle has been seen for `confirm_s`, from the cluster of cells in the walk corridor (the smaller detour = the side away from
the cells' centre; a tie -> the side with more free width, else the goal side, else left) and kept while anything of the cluster is beside the
body (until `pass_margin_m` behind it) - it flips only if the chosen side becomes blocked (a second obstacle closes the gap, or the view ends).
The bias is the angle that shifts the body by `clear_lateral_m` (body half width 0.27 + margin 0.25) past the cluster edge over the distance
left before the stop margin, rate limited, bounded; the follower returns to the route line only after the cluster is passed (side released).

It never commands a stop and never weakens one: hard stops (no reading, hard floor, brake distance, tilt, STOP / HOLD ...) are untouched.
It only says "steering can clear it" (state steer) or "cannot" (state boxed, with `boxed_s`), which the goal service uses to replan early.

SONIC cannot walk slower than 0.3 m/s, so avoidance is steering only (heading + the diagonal vy of the path walk), never a speed change.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

CELL_HALF_M = 0.025       # half of the 5 cm cost-map cell: a cell centre is that much nearer at its near edge


def free_run(cells, theta: float, half_width: float, max_len: float) -> float:
    """Distance (m) one can walk from the body origin along body-frame direction theta inside a corridor of +-half_width before the first
    occupied cell centre (near edge); max_len when nothing is in it. cells: (N, 2) body-frame xy, or None / empty."""
    if cells is None or len(cells) == 0:
        return float(max_len)
    c, s = math.cos(theta), math.sin(theta)
    along = cells[:, 0] * c + cells[:, 1] * s
    cross = -cells[:, 0] * s + cells[:, 1] * c
    m = (along > 0.0) & (along <= max_len + CELL_HALF_M) & (np.abs(cross) <= half_width)
    if not m.any():
        return float(max_len)
    return float(max(0.0, along[m].min() - CELL_HALF_M))


@dataclass(frozen=True)
class AvoidConfig:
    enabled: bool = False
    lookahead_m: float = 2.0        # corridor length checked ahead (a 0.6 m box on the line needs ~0.35 rad when seen at 2 m, > 0.6 rad at 1 m)
    half_width_m: float = 0.40      # corridor half width: body half width (runner footprint 0.37) + 3 cm. A doorway of >= 0.80 m stays passable
    max_bias_rad: float = 0.6       # bound of the heading bias
    rate_rps: float = 0.8           # the bias grows at most this fast (rad/s)
    release_rps: float = 0.4        # ... and decays this fast (slower: no snap back toward the cell)
    hold_s: float = 1.5             # minimum time a side stays latched before a blocked-side flip is allowed
    confirm_s: float = 0.3          # an obstacle must be seen this long before a side is latched (a phantom cell never steers or commits)
    diag_max_rad: float = 0.61      # the walk direction is clamped to this off the body axis (executor path_diag_max_rad)
    clear_lateral_m: float = 0.52   # lateral distance the body centre must keep from the cluster edge: body half width 0.27 + margin 0.25
    pass_margin_m: float = 0.30     # the cluster counts as passed when it is this far behind the body centre (and nothing else is beside)
    release_s: float = 0.4          # the latch is released this long after nothing is left to pass (the phantom that vanished, or the passed box)
    gap_ahead_m: float = 1.0        # the free width beside a side is measured over the cluster plus this much beyond it (a pillar or wall just after the box narrows that side)
    stop_margin_m: float = 0.35     # the shift is planned over (distance to the cluster - this): the bias is built up BEFORE the stage's stop distance
    view_half_y_m: float = 1.5      # half width of the cell view (RobotStack passes +-1.5 m): a cluster reaching its edge has an unknown end = blocked

    def __post_init__(self):
        ok = all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in
                 (self.lookahead_m, self.half_width_m, self.max_bias_rad, self.rate_rps, self.release_rps, self.hold_s,
                  self.confirm_s, self.diag_max_rad, self.clear_lateral_m, self.pass_margin_m, self.release_s,
                  self.stop_margin_m, self.view_half_y_m, self.gap_ahead_m))
        if not ok or not (0.3 <= self.lookahead_m <= 3.0 and 0.2 <= self.half_width_m <= 0.8 and 0.0 <= self.max_bias_rad <= 1.0
                          and 0.05 <= self.rate_rps <= 3.0 and 0.05 <= self.release_rps <= 3.0
                          and 0.0 <= self.hold_s <= 10.0 and 0.0 <= self.confirm_s <= 2.0 and 0.0 < self.diag_max_rad <= 1.0
                          and 0.3 <= self.clear_lateral_m <= 1.2 and 0.0 <= self.pass_margin_m <= 1.0
                          and 0.0 <= self.release_s <= 5.0 and 0.0 <= self.stop_margin_m <= 1.0 and 0.8 <= self.view_half_y_m <= 3.0 and 0.0 <= self.gap_ahead_m <= 3.0):
            raise ValueError("avoid config out of range: lookahead 0.3..3, half_width 0.2..0.8, max_bias 0..1, rates "
                             "0.05..3, hold_s 0..10, confirm_s 0..2, diag_max (0, 1], clear_lateral 0.3..1.2, pass_margin 0..1, "
                             "release_s 0..5, stop_margin 0..1, view_half_y 0.8..3, gap_ahead 0..3")


def _blank_status() -> dict:
    return {"state": "off", "side": 0, "bias": 0.0, "need_m": None, "reach_m": None, "run": None, "lookahead_m": None, "boxed": False, "boxed_s": 0.0,
            "cell": None, "cell_body": None}


class LocalAvoid:
    """Stateful steering correction. update() once per control tick; `status` is a small JSON-safe dict for the logs / the goal service."""

    LINK_M = 0.15                  # cells closer than this (bounding-box growth) belong to one obstacle

    def __init__(self, cfg: AvoidConfig | None = None):
        self.cfg = cfg or AvoidConfig()
        self.reset()

    def reset(self) -> None:
        self.bias = 0.0
        self.side = 0                  # +1 left, -1 right, 0 none: LATCHED
        self._side_t = -math.inf
        self._seen_t0 = None
        self._blocked_t0 = None        # the latched side has been blocked since
        self._free_t0 = None           # nothing left to pass since
        self._nodata_t0 = None
        self._boxed_t0 = None
        self._reach = None
        self._diag = self.cfg.diag_max_rad
        self.status = _blank_status()

    def release(self) -> None:
        """Let go of the latched side (the bias then decays at release_rps; a cell still in the corridor latches again after confirm_s).
        Used when the route is swapped for one that no longer passes the avoided cell."""
        self.side, self._blocked_t0, self._free_t0 = 0, None, None

    @property
    def active(self) -> bool:
        """An avoidance is in effect (a side is latched or the bias has not decayed): the follower keeps the route direction, no line-return pull."""
        return self.cfg.enabled and (self.side != 0 or abs(self.bias) > 0.02)

    def _clamp(self, a: float) -> float:
        return max(-self._diag, min(self._diag, a))

    # ------------------------------------------------------------------------------------------------------------ geometry
    def _cluster(self, along, cross, seeds):
        """Mask over the candidate cells of everything connected (single linkage, LINK_M) to the seed cells: a flood fill on a 5 cm grid."""
        res = 0.05
        k = int(round(self.LINK_M / res))
        a0, c0 = float(along.min()), float(cross.min())
        ia = np.rint((along - a0) / res).astype(int)
        ic = np.rint((cross - c0) / res).astype(int)
        occ = np.zeros((int(ia.max()) + 1, int(ic.max()) + 1), dtype=bool)
        occ[ia, ic] = True
        front = np.zeros_like(occ)
        front[ia[seeds], ic[seeds]] = True
        for _ in range(200):
            grow = front.copy()                                   # square window of radius k (max filter by shifts)
            for ax in (0, 1):
                acc = grow.copy()
                for d in range(1, k + 1):
                    sl_a, sl_b = [slice(None)] * 2, [slice(None)] * 2
                    sl_a[ax], sl_b[ax] = slice(d, None), slice(None, -d)
                    acc[tuple(sl_a)] |= grow[tuple(sl_b)]
                    acc[tuple(sl_b)] |= grow[tuple(sl_a)]
                grow = acc
            new = grow & occ & ~front
            if not new.any():
                break
            front |= new
        return front[ia, ic]

    def _side_info(self, s: int, along, cross, inc):
        """For a detour on side s: (edge, gap, blocked). edge = the cluster's extent toward s (m, can be negative); gap = free lateral width
        beyond it up to the next cell in the passage zone (inf = none seen); blocked = the passage is narrower than the corridor (2 x half width) or
        the cluster runs into the end of the view (unknown)."""
        c = self.cfg
        e = float((s * cross[inc]).max())
        a_lo, a_hi = float(along[inc].min()) - 0.2, float(along[inc].max()) + c.gap_ahead_m
        other = (~inc) & (along >= a_lo) & (along <= a_hi) & (s * cross > e)
        gap = float((s * cross[other]).min() - e) if other.any() else math.inf
        too_wide = e + c.clear_lateral_m > math.tan(c.max_bias_rad) * c.lookahead_m      # the bounded steering cannot shift this far within the look-ahead
        blocked = gap < 2.0 * c.half_width_m or e >= c.view_half_y_m - 0.1 or too_wide
        return e, gap, blocked

    def update(self, cells, d0: float, dt: float, now: float, remaining_m: float = math.inf, goal_side: int = 0,
               diag_max_rad: float | None = None) -> float:
        """cells: (N, 2) occupied cell centres in the body frame, or None (no healthy map: no new steering, the bias decays).
        d0: the walk direction WITHOUT avoidance in the body frame (rad). remaining_m: path length left (cells beyond the end of the
        path are ignored). goal_side: +1 / -1 = the goal lies left / right of the route line (tie-break of the side choice), 0 unknown.
        diag_max_rad: the diagonal the follower allows RIGHT NOW (the executor's ramped, state dependent limit); None = cfg.diag_max_rad.
        Returns the heading bias (rad, + left)."""
        c = self.cfg
        self._diag = c.diag_max_rad if diag_max_rad is None or not (isinstance(diag_max_rad, (int, float)) and 0.0 < diag_max_rad <= 1.0) \
            else float(diag_max_rad)
        if not c.enabled:
            self.bias = 0.0
            self.status = _blank_status()
            return 0.0
        dt = dt if 0.0 < dt <= 0.5 else 0.05
        L = min(c.lookahead_m, max(0.0, remaining_m) + 0.2)
        target, state, run0, need, cell = 0.0, "clear", None, None, None
        if cells is None or not np.isfinite(d0) or L < 0.3:
            state = "nodata"
            self._seen_t0 = None
            self._nodata_t0 = self._nodata_t0 if self._nodata_t0 is not None else now
            if self.side != 0 and now - self._nodata_t0 >= max(c.hold_s, c.release_s):
                self.side = 0                                          # no map for long: the latch does not outlive what it was based on
        else:
            self._nodata_t0 = None
            cells = np.asarray(cells, dtype=float).reshape(-1, 2)
            th0 = self._clamp(d0)
            cs, sn = math.cos(th0), math.sin(th0)
            along = cells[:, 0] * cs + cells[:, 1] * sn
            cross = -cells[:, 0] * sn + cells[:, 1] * cs
            # a candidate cell is one that matters for a detour: ahead (within the look-ahead) or just beside / behind the body centre
            cand = (along > -c.pass_margin_m) & (along <= L + CELL_HALF_M + 0.5) & (np.abs(cross) <= c.view_half_y_m)
            blk = (along > 0.0) & (along <= L + CELL_HALF_M) & (np.abs(cross) <= c.half_width_m)
            run0 = float(max(0.0, along[blk].min() - CELL_HALF_M)) if blk.any() else float(L)
            if blk.any():
                i = int(np.argmin(np.where(blk, along, np.inf)))
                cell = (float(cells[i, 0]), float(cells[i, 1]))
            if self.side == 0:
                if not blk.any():
                    self._seen_t0 = None
                    self._boxed_t0 = None
                else:
                    self._seen_t0 = self._seen_t0 if self._seen_t0 is not None else now
                    if now - self._seen_t0 < c.confirm_s:
                        state = "seen"                                 # not yet: a phantom never latches and never steers
                    else:
                        seeds = blk[cand]
                        target, state, need = self._latch(along[cand], cross[cand], seeds, run0, now, goal_side)
            else:
                target, state, need = self._follow(along[cand], cross[cand], blk[cand], run0, now)
        # slew: grow at rate_rps, decay at release_rps
        step = (c.rate_rps if abs(target) > abs(self.bias) else c.release_rps) * dt
        self.bias += max(-step, min(step, target - self.bias))
        self.bias = max(-c.max_bias_rad, min(c.max_bias_rad, self.bias))
        boxed = state == "boxed"
        self._boxed_t0 = (self._boxed_t0 if self._boxed_t0 is not None else now) if boxed else None
        self.status = {"state": state, "side": int(self.side), "bias": round(self.bias, 3),
                       "need_m": None if need is None else round(float(need), 3),
                       "reach_m": None if (self._reach is None or need is None) else round(float(self._reach), 3), "run": None if run0 is None else round(run0, 3),
                       "lookahead_m": round(float(L), 3), "boxed": bool(boxed),
                       "boxed_s": 0.0 if self._boxed_t0 is None else round(now - self._boxed_t0, 3),
                       "cell": cell, "cell_body": None if cell is None else [round(cell[0], 3), round(cell[1], 3)]}
        return self.bias

    # ------------------------------------------------------------------------------------------------------------ decisions
    def _target(self, s: int, e: float, near: float):
        """Bias (signed) that shifts the body to e + clear_lateral past the cluster over the distance left before the stop margin; (target, need)."""
        c = self.cfg
        need = e + c.clear_lateral_m
        b = min(c.max_bias_rad, self._diag)             # diagnosis only: lateral room of the stage's footprint corridor at the best heading (< 0 = the stage will cut it)
        self._reach = near * math.sin(b) - e * math.cos(b) - c.half_width_m
        if need <= 0.02:
            return 0.0, max(0.0, need)
        d = max(near - c.stop_margin_m, 0.25)
        return s * min(c.max_bias_rad, math.atan2(need, d)), need

    def _latch(self, along, cross, seeds, run0, now, goal_side):
        inc = self._cluster(along, cross, seeds)
        info = {s: self._side_info(s, along, cross, inc) for s in (1, -1)}
        near = max(0.0, float(along[inc].min()) - CELL_HALF_M)
        free = [s for s in (1, -1) if not info[s][2]]
        if not free:
            return 0.0, "boxed", None
        if len(free) == 1:
            s = free[0]
        else:
            eL, eR = info[1][0], info[-1][0]
            if abs(eL - eR) > 0.05:
                s = 1 if eL < eR else -1                              # the smaller detour = away from the cells' centre
            elif abs(info[1][1] - info[-1][1]) > 0.05 and not (math.isinf(info[1][1]) and math.isinf(info[-1][1])):
                s = 1 if info[1][1] > info[-1][1] else -1             # the side with more free width
            elif goal_side != 0:
                s = 1 if goal_side > 0 else -1
            else:
                s = 1
        self.side, self._side_t = s, now
        self._blocked_t0 = self._free_t0 = None
        tgt, need = self._target(s, info[s][0], near)
        return tgt, "steer", need

    def _follow(self, along, cross, blk, run0, now):
        c = self.cfg
        s = self.side
        seeds = blk | ((s * cross < 0.0) & (np.abs(cross) <= c.clear_lateral_m + 0.3))
        if len(along) == 0 or not seeds.any():
            # nothing left to pass: release the latch after release_s (the passed box, or the phantom that vanished); the bias decays
            self._free_t0 = self._free_t0 if self._free_t0 is not None else now
            if now - self._free_t0 >= c.release_s:
                self.side, self._blocked_t0, self._free_t0 = 0, None, None
            return 0.0, "passed", None
        self._free_t0 = None
        inc = self._cluster(along, cross, seeds)
        e, gap, blocked = self._side_info(s, along, cross, inc)
        near = max(0.0, float(along[inc].min()) - CELL_HALF_M)
        if blocked:
            self._blocked_t0 = self._blocked_t0 if self._blocked_t0 is not None else now
            if now - self._blocked_t0 >= c.confirm_s and now - self._side_t >= c.hold_s:
                eo, go_, bo = self._side_info(-s, along, cross, inc)
                if not bo:                                             # the chosen side closed and the other is open: the only flip
                    self.side, self._side_t, self._blocked_t0 = -s, now, None
                    tgt, need = self._target(-s, eo, near)
                    return tgt, "steer", need
                return 0.0, "boxed", None
            if now - self._blocked_t0 >= c.confirm_s:
                return 0.0, "boxed", None                              # blocked, no flip yet (hold): stay on the line, report it
        else:
            self._blocked_t0 = None
        tgt, need = self._target(s, e, near)
        return tgt, ("steer" if need > 0.02 else "passing"), need
