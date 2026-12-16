"""Obstacle distance source that sees LOW objects and ignores the robot's OWN arms and legs. numpy + the URDF only.

Why (robot, 2026-12): the lidar-only guard (nav/lidar_distance.py) stopped for people and walls but missed boxes at the feet, because it
drops everything lower than z_min 0.2 m and closer than min_range 0.4 m (that blind radius stood in for a self filter), and the inverted
head lidar cannot see the floor closer than about 0.8 m at all. This source:
* fuses the lidar scan with the DOWN depth camera (which sees the floor near the feet);
* removes returns on the robot's own body (sensors/own_body: link capsules from the MEASURED joints, grown by speed x latency, plus a held
  object), instead of blinding a 0.4 m radius;
* levels the points with the IMU roll / pitch and measures heights from the floor actually seen;
* reports the HORIZONTAL distance along the travel direction (x forward from the body origin; height never enters the distance), the
  same meaning as LidarDistance, so the existing ObstacleStage thresholds keep their meaning;
* remembers obstacle cells for `memory_s` in the odometry frame (when a pose is given), so a box that slides under both sensors as the
  robot reaches it does not vanish.

Contract of nav/obstacle_stage.py: float >= 0 = reading, math.inf = nothing in range, None = no reading (the stage stops: fail closed).
None when: a sensor is missing / stale / implausible (empty, covered), joints or attitude are missing, a configured pose is missing, the
pose jumped (latched until clear_memory()), or the worker has not produced a fresh result.
Memory: an obstacle cell is dropped only when the floor is SEEN there with nothing on it, or the robot is far from it - never by time, so a
box under both sensors stays. Its heavy work belongs in the GuardWorker thread, not in the 50 Hz loop.

LIMITS (not solved here): an object already inside the blind zone at start-up is never seen (keep ~0.8 m clear before arming); low objects
BEHIND the robot are not visible (no rear depth); drop-offs and stairs down are not detected.
UNMEASURED on the robot: every radius, z_min and the cell count. Check them with a standing capture before walking.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass

import numpy as np

from ..g1_layout import WAIST_JOINTS
from ..pipeline.perception.ground import gravity_align
from ..sensors.own_body import BODY_JOINTS, OwnBody, shared
from ..sensors.self_model import waist_correct
from .turn_sides import radial_sides


@dataclass(frozen=True)
class FootprintConfig:
    half_width: float = 0.35          # m, corridor around the travel direction
    z_min: float = 0.06               # m above the seen floor: lower is floor / noise
    z_max: float = 1.3
    max_range: float = 3.0
    cell_m: float = 0.05              # horizontal cell; a cell is an obstacle with >= cell_min_points returns
    cell_min_points: int = 3
    pelvis_height_m: float = 0.78
    floor_window_m: float = 0.15      # points this close to z = 0 (levelled) vote for the floor height
    floor_clamp_m: float = 0.04       # the floor correction is limited: a platform must never become "the floor"
    floor_plane: bool = False         # fit the floor as a plane (height + small tilt) instead of a height only; off = today's behaviour
    floor_tilt_max_deg: float = 3.0   # the fitted tilt may differ from the IMU's by at most this
    max_age_s: float = 0.3
    require_depth: bool = True        # False: lidar only (no low objects closer than ~1 m)
    min_points: int = 200             # a sensor with fewer valid returns than this is blind (covered, dead)
    memory: bool = True               # needs pose_fn
    free_frames: int = 3              # floor seen in a cell with nothing on it in this many updates: forgotten
    memory_keepout_m: float = 0.30    # cells closer than this to the body axis are not remembered (own-limb leaks)
    lidar_origin: tuple = (0.0, 0.0, 1.24)        # where each sensor looks from (body frame, waist at zero): for "seen through" below
    depth_origin: tuple = (0.054, 0.018, 1.254)
    see_bin_deg: float = 1.5          # direction bin; a cell is seen through when EVERY return in its direction is farther than the cell ...
    see_margin_m: float = 0.15        # ... by this much
    body_inside_m: float = 0.15     # a cell (live or remembered) this close to the body axis is inside the robot itself: never an obstacle
    memory_keep_s: float = 10.0     # a remembered cell no sensor has hit for this long is forgotten (a phantom can never stay) ...
    memory_low_top_m: float = 0.5   # ... unless it is lower than this: a low object at the feet drops out of view ...
    memory_low_keep_s: float = 60.0 # ... and is kept this long
    memory_confirm: int = 1          # updates that must see a new cell before it is remembered (1 = at once); robot yaml: 3, so a noisy
                                     # depth frame cannot leave a phantom. What is seen NOW counts at once whatever this is.
    forget_m: float = 4.0             # cells this far from the robot are dropped
    live_confirm: int = 1            # updates (of the last 3) that must see a cell, within live_match_m, before it counts; 1 = at once.
    live_match_m: float = 0.10       # robot yaml: 2, so a one-frame speck neither stops the robot nor is remembered
    pose_jump_settle_s: float = 0.0  # > 0: after a pose jump forget the memory and read again after this long; 0 = stop until CLEAR MEMORY
    pose_jump_m: float = 0.2          # a larger step between two updates: localisation jumped
    pose_jump_rad: float = 0.25       # the same for the heading


# The person leading by the hand (operator, 2026-12-16): while they do, cells on their side whose top is above GUIDE_Z are not
# obstacles. BLIND there to table edges and shelves. Lower cells, the other side and straight ahead stay as they are.
GUIDE_X, GUIDE_Y, GUIDE_Z = (-0.3, 0.8), (0.10, 0.80), 0.5


def without_guide(cells: np.ndarray, side: int) -> np.ndarray:
    if not side or not len(cells):
        return cells
    y = cells[:, 1] * side
    box = (cells[:, 0] >= GUIDE_X[0]) & (cells[:, 0] <= GUIDE_X[1]) & (y >= GUIDE_Y[0]) & (y <= GUIDE_Y[1]) & (cells[:, 2] >= GUIDE_Z)
    return cells[~box]


# "Follow person" (operator, 2026-12-16): the person followed stops the robot like anything else while seen, but is not REMEMBERED
# (cells this close to them), and the way to them is planned without those cells.
PERSON_R = 0.45

# "Forget people who have left" (page switch, operator 2026-12-16): a person who had stood behind the robot stayed remembered for 60 s. The
# head lidar sees anything this TALL from this far out, so one not hit for this long has gone. A tall thing hidden from the lidar (by the
# robot's own head or arms) is then forgotten too; low things are remembered as before.
PEOPLE_TOP_M, PEOPLE_MIN_D, PEOPLE_KEEP_S = 0.9, 0.35, 2.0


def without_person(cells: np.ndarray, person) -> np.ndarray:
    if person is None or not len(cells):
        return cells
    return cells[np.hypot(cells[:, 0] - person[0], cells[:, 1] - person[1]) > PERSON_R]


# ------------------------------------------------------------------ obstacle cells and distance
def floor_height(levelled: np.ndarray, cfg: FootprintConfig) -> float:
    """Small floor-height correction: a LOW percentile of the returns near z = 0, clamped to +-floor_clamp_m (0.0 with too few)."""
    z = levelled[:, 2]
    m = (np.abs(z) <= cfg.floor_window_m) & (np.hypot(levelled[:, 0], levelled[:, 1]) <= 2.0)
    if int(m.sum()) < 50:
        return 0.0
    return float(np.clip(np.percentile(z[m], 30), -cfg.floor_clamp_m, cfg.floor_clamp_m))


def floor_plane(levelled: np.ndarray, cfg: FootprintConfig) -> tuple[float, float, float]:
    """(a, b, c): the floor is z = a*x + b*y + c in the levelled frame, fitted to the returns near it. Falls back to the height-only
    correction (0, 0, floor_height) with too few points or points that do not spread over the floor (a line or a corner says nothing about tilt).
    Returns above the plane (an object's top) are left out of the fit, and the result is clamped: tilt to floor_tilt_max_deg, height to floor_clamp_m."""
    c0 = floor_height(levelled, cfg)
    x, y, z = levelled[:, 0], levelled[:, 1], levelled[:, 2]
    near = (np.abs(z - c0) <= cfg.floor_window_m) & (np.hypot(x, y) <= 2.0)
    if int(near.sum()) < 50:
        return 0.0, 0.0, c0
    plane = np.array([0.0, 0.0, c0])
    for _ in range(3):
        r = z - (plane[0] * x + plane[1] * y + plane[2])
        m = near & (r >= -0.05) & (r <= 0.03)                     # tight above: an object's top is not floor
        if int(m.sum()) < 50 or x[m].std() < 0.2 or y[m].std() < 0.2:
            return 0.0, 0.0, c0
        A = np.c_[x[m], y[m], np.ones(int(m.sum()))]
        plane = np.linalg.lstsq(A, z[m], rcond=None)[0]
    t = math.tan(math.radians(cfg.floor_tilt_max_deg))
    return float(np.clip(plane[0], -t, t)), float(np.clip(plane[1], -t, t)), float(np.clip(plane[2], -cfg.floor_clamp_m, cfg.floor_clamp_m))


def _cell_keys(xy: np.ndarray, res: float) -> np.ndarray:
    ij = np.floor(xy / res).astype(np.int64)
    return (ij[:, 0] + 1_000_000) * 4_000_000 + (ij[:, 1] + 1_000_000)


def obstacle_cells(levelled: np.ndarray, floor_z: float, cfg: FootprintConfig) -> np.ndarray:
    """(M, 3) cell centres (x, y, highest z above the floor) of cells with >= cell_min_points returns in the obstacle height band."""
    if len(levelled) == 0:
        return np.zeros((0, 3))
    h = levelled[:, 2] - floor_z
    p = levelled[(h >= cfg.z_min) & (h <= cfg.z_max) & (np.hypot(levelled[:, 0], levelled[:, 1]) <= cfg.max_range + 0.5)]
    if len(p) == 0:
        return np.zeros((0, 3))
    ij = np.floor(p[:, :2] / cfg.cell_m).astype(np.int64)
    key = (ij[:, 0] + 100000) * 1_000_000 + (ij[:, 1] + 100000)
    order = np.argsort(key, kind="stable")
    key, p = key[order], p[order]
    start = np.nonzero(np.r_[True, key[1:] != key[:-1]])[0]
    count = np.diff(np.r_[start, len(key)])
    top = np.maximum.reduceat(p[:, 2], start) - floor_z
    keep = count >= cfg.cell_min_points
    centres = (np.floor(p[start[keep], :2] / cfg.cell_m) + 0.5) * cfg.cell_m
    return np.c_[centres, top[keep]]


TURNING_RAD_S, TURN_SETTLE_S = 0.15, 1.0       # planner points are not learnt while turning, or just after
SOLID_AFTER_S, SOLID_KEEP_S = 1.0, 1.5


def corridor_distance(cells: np.ndarray, direction: int, cfg: FootprintConfig) -> tuple[float, np.ndarray | None]:
    """Horizontal distance along the travel direction to the nearest obstacle cell in the corridor (math.inf = none), and that cell."""
    if len(cells) == 0:
        return math.inf, None
    ax = cells[:, 0] * (1 if direction >= 0 else -1)
    m = (ax > 0.0) & (ax <= cfg.max_range) & (np.abs(cells[:, 1]) <= cfg.half_width)
    if not m.any():
        return math.inf, None
    i = np.nonzero(m)[0][int(np.argmin(ax[m]))]
    return float(max(0.0, ax[i] - 0.5 * cfg.cell_m)), cells[i]


def _polar(p: np.ndarray, origin: np.ndarray, bin_deg: float):
    d = p - origin
    r = np.sqrt(np.einsum("ij,ij->i", d, d))
    az = np.floor(np.degrees(np.arctan2(d[:, 1], d[:, 0])) / bin_deg).astype(np.int64)
    el = np.floor(np.degrees(np.arcsin(np.clip(d[:, 2] / np.maximum(r, 1e-9), -1.0, 1.0))) / bin_deg).astype(np.int64)
    return az * 100000 + el, r


def ray_index(origin: np.ndarray, points: np.ndarray, bin_deg: float) -> tuple:
    """(direction keys sorted, nearest return distance per direction) of one sensor's scan."""
    key, r = _polar(points, origin, bin_deg)
    order = np.argsort(key, kind="stable")
    key, r = key[order], r[order]
    first = np.flatnonzero(np.r_[True, np.diff(key) != 0])
    return key[first], np.minimum.reduceat(r, first)


def seen_through(cells_xyz: np.ndarray, origin: np.ndarray, index: tuple, bin_deg: float, margin: float) -> np.ndarray:
    """For each point of `cells_xyz`: True when the sensor at `origin` has returns in that direction and all of them are farther away,
    i.e. its rays went through the spot. No return there, or one at or before the spot (an object, or something in the way) = False."""
    keys, near = index
    if not len(cells_xyz) or not len(keys):
        return np.zeros(len(cells_xyz), bool)
    ck, cr = _polar(cells_xyz, origin, bin_deg)
    i = np.minimum(np.searchsorted(keys, ck), len(keys) - 1)
    return (keys[i] == ck) & (near[i] > cr + margin)


class FootprintGuard:
    """Computes the readings. Use it through GuardWorker on the robot.

    lidar, depth: objects with a NON-BLOCKING latest() -> frame with `.stamp` (time.monotonic) and `.points` (N, 3) in the ground-referenced
    body frame with the waist at zero; joints_fn() -> {joint name: rad} or None; attitude_fn() -> (roll, pitch) or None;
    pose_fn() -> (x, y, yaw) in odom, or None when localisation is not healthy.
    """

    debug_path: str | None = None          # set by the guard process on the robot (see _explain)
    _explained = -1e9
    clock = staticmethod(time.monotonic)
    _last_hit: dict = {}                   # (replaced, never changed in place)
    _candidate: dict = {}                  # the same
    _recent: tuple = ()                    # raw cell centres of the last two updates (live_confirm)
    _settle_until: float = -math.inf       # after a pose jump
    _solid: dict = {}                      # odom 0.1 m cell -> (first, last) time seen live (route planner)
    _solid_pose: tuple | None = None
    _turned_at: float = -math.inf
    forget_people = False     # page switch: a tall remembered thing not hit for PEOPLE_KEEP_S has left (see _unexpired)
    person = None             # follow person: (x, y) body frame of the person followed (without_person)
    guide_side = 0            # follow hand: +1 / -1 = a person leads on the left / right (without_guide)

    def __init__(self, lidar, depth=None, joints_fn=None, attitude_fn=None, pose_fn=None, cfg: FootprintConfig = FootprintConfig(),
                 clock=time.monotonic, body: OwnBody | None = None):
        if lidar is None or joints_fn is None or attitude_fn is None:
            raise ValueError("FootprintGuard needs a lidar, joints_fn and attitude_fn")
        if cfg.require_depth and depth is None:
            raise ValueError("require_depth is set but there is no depth source")
        if cfg.memory and pose_fn is None:
            raise ValueError("the obstacle memory needs pose_fn (or set memory=False and accept that low objects vanish when close)")
        self.lidar, self.depth, self.cfg, self.clock = lidar, depth, cfg, clock
        self.joints_fn, self.attitude_fn, self.pose_fn = joints_fn, attitude_fn, pose_fn
        self._body = (shared() if body is None else body).tracker()    # own-body mask; the shared body carries the held object
        self._lock = threading.Lock()                   # update() (worker) against clear_memory() (operator)
        self.generation = 0                             # bumped by clear_memory: older results are void
        self._key: tuple | None = None
        self._points = np.zeros((0, 3))
        self._own = np.zeros((0, 3))
        self._cells = np.zeros((0, 3))                  # body frame: this update plus remembered
        self._last_hit: dict = {}                      # memory cell key -> clock time a sensor last hit it
        self._mem = np.zeros((0, 4))                    # odom x, y, top height, times seen free
        self._pose = None
        self._jumped = False
        self._stamp = None                              # oldest input stamp of the last good update
        self.info: dict = {"reason": "no update yet"}

    def clear_memory(self) -> None:
        """Operator action (and after a pose jump): forget every remembered cell."""
        with self._lock:
            self.generation += 1
            self._mem, self._pose, self._jumped, self._key = np.zeros((0, 4)), None, False, None
            self._last_hit, self._recent, self._candidate, self._settle_until = {}, (), {}, -math.inf
            self._solid, self._solid_pose = {}, None
            self._stamp, self._cells = None, np.zeros((0, 3))          # no reading until the next update
            self.info = {"reason": "memory cleared"}

    def _fail(self, reason: str) -> None:
        self._stamp, self._key = None, None
        self.info = {"reason": reason}

    def update(self) -> None:
        """One processing step from the newest frames (nothing to do when they have not changed)."""
        with self._lock:
            self._update()

    def _update(self) -> None:
        c = self.cfg
        sources = [("lidar", self.lidar)] + ([("depth", self.depth)] if c.require_depth else [])
        frames = []
        for name, src in sources:
            f = src.latest()
            age = None if f is None else self.clock() - f.stamp           # clock AFTER latest(): a frame can arrive in between
            if age is None or not (-0.005 <= age <= c.max_age_s):
                return self._fail(f"{name}: no fresh frame")
            frames.append((name, f))
        joints = self.joints_fn()
        att = self.attitude_fn()
        if not joints or any(n not in joints for n in BODY_JOINTS):
            return self._fail("no joint state: the own body cannot be masked")
        if att is None:
            return self._fail("no attitude")
        pose = None
        if c.memory:
            pose = self.pose_fn()
            if pose is None:
                return self._fail("no pose")                             # the memory is kept for when the pose returns
            pose = tuple(float(v) for v in pose)
            if self._pose is not None:
                turned = abs(math.remainder(pose[2] - self._pose[2], 2.0 * math.pi))
                if math.hypot(pose[0] - self._pose[0], pose[1] - self._pose[1]) > c.pose_jump_m or turned > c.pose_jump_rad:
                    self._jumped = True
            if self._jumped and c.pose_jump_settle_s > 0:
                # the remembered points sit in the old frame: forget them and look again (operator 2026-12-14). Not ready until then.
                self._mem, self._last_hit, self._recent, self._candidate = np.zeros((0, 4)), {}, (), {}
                self._solid, self._solid_pose = {}, None
                self._jumped, self._settle_until = False, self.clock() + c.pose_jump_settle_s
            self._pose = pose if self.clock() < self._settle_until else self._pose
            if self.clock() < self._settle_until:
                return self._fail("pose jumped: forgot the memory, looking again")
            if self._jumped:
                return self._fail("pose jumped: check around the robot, then clear the memory")
        key = tuple(f.stamp for _n, f in frames)
        if key == self._key:
            return
        t_work = time.perf_counter()
        ages = {name: round(1000 * (self.clock() - f.stamp)) for name, f in frames}      # input age when the work starts (ms)
        waist = [float(joints[n]) for n in WAIST_JOINTS]
        body = self._body.update(joints, c.pelvis_height_m, self.clock())
        clouds, owns, floors, seen_floor, views = [], [], {}, [], []
        for name, f in frames:
            p = np.asarray(f.points, float).reshape(-1, 3)
            p = p[np.isfinite(p).all(axis=1)]
            if len(p) < c.min_points:
                return self._fail(f"{name}: blind ({len(p)} returns)")
            p = waist_correct(p, waist, c.pelvis_height_m)
            p = p[np.hypot(p[:, 0], p[:, 1]) <= c.max_range + 0.5]
            own = body.mask(p)
            owns.append(p[own])
            origin = waist_correct(np.array([c.lidar_origin if name == "lidar" else c.depth_origin], float), waist, c.pelvis_height_m)
            origin = gravity_align(origin, float(att[0]), float(att[1]))[0]
            everything = gravity_align(p, float(att[0]), float(att[1]))     # the robot's own body blocks the view too
            p = gravity_align(p[~own], float(att[0]), float(att[1]))
            if c.floor_plane:                                             # per sensor: their mounts are calibrated separately
                fa, fb, fz = floor_plane(p, c)
                level = lambda a: a - np.stack([np.zeros(len(a)), np.zeros(len(a)), fa * a[:, 0] + fb * a[:, 1] + fz], axis=1)
            else:
                fz = floor_height(p, c)
                level = lambda a: a - np.array([0.0, 0.0, fz])
            p = level(p)
            views.append((level(origin[None, :])[0], level(everything)))    # what this sensor saw through (frees memory cells)
            floor = p[np.abs(p[:, 2]) < c.z_min]
            if len(floor) < c.min_points // 4 and int((p[:, 2] >= c.z_min).sum()) < c.min_points:
                return self._fail(f"{name}: blind (neither floor nor surfaces seen)")
            floors[name] = round(fz, 3) if not c.floor_plane else [round(fa, 4), round(fb, 4), round(fz, 3)]
            clouds.append(p)
            seen_floor.append(floor)
        p = np.vstack(clouds)
        cells = obstacle_cells(p, 0.0, c)
        cells = cells[np.hypot(cells[:, 0], cells[:, 1]) >= c.body_inside_m]      # the robot itself (own-body mask leaks, its rope)
        cells = without_guide(self._steady(cells), self.guide_side)
        self._track_solid(cells, pose)
        if c.memory:
            cells = self._remember(cells, np.vstack(seen_floor), pose, views)
            self._pose = pose
            cells = without_guide(cells, self.guide_side)
        self._points, self._own, self._cells = p, np.vstack(owns), cells
        self._stamp, self._key = min(key), key
        if self.debug_path:
            self._explain(names=[n for n, _f in frames], clouds=clouds, cells=cells)
        self.info = {"reason": "ok", "floor_z": floors, "own_returns": int(len(self._own)), "cells": int(len(cells)),
                     "remembered": int(len(self._mem))}
        self.info.update(input_age_ms=ages, update_ms=round(1000 * (time.perf_counter() - t_work)))

    def _steady(self, cells: np.ndarray) -> np.ndarray:
        """Anti-flicker: a cell counts only when live_confirm of the last three updates (this one included) saw something within
        live_match_m of it. The first update after a start or a clear has no history and passes everything."""
        c, history = self.cfg, self._recent
        if c.live_confirm <= 1:
            return cells
        self._recent = (history + (cells[:, :2].copy(),))[-2:]
        if not history or not len(cells):
            return cells
        # grid lookup, not point against point (that took 0.1-0.7 s with a few thousand cells and starved the guard, 2026-12-14)
        res = c.cell_m
        r = int(c.live_match_m / res + 1e-9)
        offsets = np.array([(i, j) for i in range(-r, r + 1) for j in range(-r, r + 1) if i * i + j * j <= r * r + 1e-9])
        key = lambda a: (a[:, 0] + (1 << 20)) * (1 << 21) + a[:, 1] + (1 << 20)
        ij = np.floor(cells[:, :2] / res).astype(np.int64)
        seen = np.ones(len(cells), dtype=int)
        for old in history:
            if len(old):
                around = (np.floor(old[:, :2] / res).astype(np.int64)[:, None, :] + offsets[None, :, :]).reshape(-1, 2)
                seen += np.isin(key(ij), key(around))
        return cells[seen >= min(c.live_confirm, 1 + len(history))]

    def _explain(self, names: list, clouds: list, cells: np.ndarray) -> None:
        """At most every 2 s, when something is closer than a turn needs (0.45 m) ahead or behind: write which cell and which sensor
        sees it now (no points from either = it is remembered). Diagnostics only."""
        c = self.cfg
        near = [(d, hit, way) for way in (1, -1) for d, hit in [corridor_distance(cells, way, c)] if hit is not None and d < 0.45]
        if not near or self.clock() - self._explained < 2.0:
            return
        self._explained = self.clock()
        for dist, hit, way in near:
            row = {"wall": round(time.time(), 2), "way": "ahead" if way > 0 else "behind", "distance": round(dist, 3),
                   "hit_x_y_top": [round(float(v), 3) for v in hit]}
            row["floor_slope_x_y_height"] = {n: [round(float(v), 3) for v in floor_plane(p, c)] for n, p in zip(names, clouds)}
            for name, p in zip(names, clouds):                     # the sensor's points in and around the blocking cell
                q = p[(np.abs(p[:, 0] - hit[0]) <= 0.08) & (np.abs(p[:, 1] - hit[1]) <= 0.08) & (p[:, 2] >= c.z_min) & (p[:, 2] <= c.z_max)]
                floor = (np.abs(p[:, 0] - hit[0]) <= 0.08) & (np.abs(p[:, 1] - hit[1]) <= 0.08) & (np.abs(p[:, 2]) < c.z_min)
                row[name] = {"points": int(len(q)), "floor_points": int(floor.sum())}
                if len(q):
                    row[name].update({k: [round(float(v), 2) for v in np.percentile(q[:, i], (5, 50, 95))] for i, k in enumerate("xyz")})
            try:
                with open(self.debug_path, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
            except OSError:
                pass

    def _remember(self, now_cells: np.ndarray, floor_pts: np.ndarray, pose, views=()) -> np.ndarray:
        """Merge this update into the odom memory, drop cells now seen free or far away; returns all cells in the body frame."""
        c = self.cfg
        x, y, yaw = pose
        R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        res = c.cell_m
        odom_now = now_cells[:, :2] @ R.T + (x, y)
        mem = self._mem
        if len(mem):
            fw = floor_pts[:, :2] @ R.T + (x, y)
            mk = _cell_keys(mem[:, :2], res)
            again = np.isin(mk, _cell_keys(odom_now, res))
            seen_free = np.isin(mk, _cell_keys(fw, res))
            # or the rays went through it, at its top AND half way down (a table top gone, legs still there, is not "free")
            body = (mem[:, :2] - (x, y)) @ R
            top = np.c_[body, mem[:, 2]]
            mid = np.c_[body, np.maximum(0.5 * mem[:, 2], c.z_min)]
            through_top = through_mid = np.zeros(len(mem), bool)
            for origin, pts in views:
                index = ray_index(origin, pts, c.see_bin_deg)
                through_top = through_top | seen_through(top, origin, index, c.see_bin_deg, c.see_margin_m)
                through_mid = through_mid | seen_through(mid, origin, index, c.see_bin_deg, c.see_margin_m)
            seen_free = (seen_free | (through_top & through_mid)) & ~again
            mem[:, 3] = np.where(again, 0, mem[:, 3] + seen_free)             # an unobserved cell keeps its count: sparse scans
            d = np.hypot(mem[:, 0] - x, mem[:, 1] - y)
            mem = mem[(mem[:, 3] < c.free_frames) & (d <= c.forget_m) & (d >= c.body_inside_m)]
        keep = np.hypot(now_cells[:, 0], now_cells[:, 1]) > c.memory_keepout_m
        if self.guide_side:                 # led by the hand: a walking person must not leave a remembered trail (low things still do)
            keep = keep & (now_cells[:, 2] < GUIDE_Z)
        if self.person is not None:         # followed: seen live like anyone, but never remembered (no trail to stop at)
            keep = keep & (np.hypot(now_cells[:, 0] - self.person[0], now_cells[:, 1] - self.person[1]) > PERSON_R)
        add = np.c_[odom_now[keep], now_cells[keep, 2], np.zeros(int(keep.sum()))]
        if c.memory_confirm > 1 and len(add):
            add = add[self._confirmed(_cell_keys(add[:, :2], res).tolist(), _cell_keys(mem[:, :2], res).tolist() if len(mem) else [])]
        if len(add):
            mem = mem[~np.isin(_cell_keys(mem[:, :2], res), _cell_keys(add[:, :2], res))] if len(mem) else mem
            mem = np.vstack([mem, add])
        self._mem = mem
        mem = self._mem = self._unexpired(mem, _cell_keys(odom_now, res), (x, y))
        old = mem[~np.isin(_cell_keys(mem[:, :2], res), _cell_keys(odom_now, res))] if len(mem) else mem
        if not len(old):
            return now_cells
        body = (old[:, :2] - (x, y)) @ R
        return np.vstack([now_cells, np.c_[body, old[:, 2]]])

    def _confirmed(self, keys: list, remembered: list) -> np.ndarray:
        """Which of the cells seen now have been seen often enough to be remembered. A candidate not seen for 1 s starts again."""
        t, have, seen, ok = self.clock(), set(remembered), {}, []
        for k in keys:
            n, last = self._candidate.get(k, (0, t))
            n = n + 1 if t - last <= 1.0 else 1
            seen[k] = (n, t)
            ok.append(k in have or n >= self.cfg.memory_confirm)
        self._candidate = {**{k: v for k, v in self._candidate.items() if t - v[1] <= 1.0}, **seen}
        return np.array(ok, bool)

    def _unexpired(self, mem: np.ndarray, hit_now: np.ndarray, at=(0.0, 0.0)) -> np.ndarray:
        """`mem` without the cells that no sensor has hit for too long. A cell hit in this update starts again from zero."""
        c, t = self.cfg, self.clock()
        keys = _cell_keys(mem[:, :2], c.cell_m).tolist()
        now = set(hit_now.tolist())
        last = [t if k in now else self._last_hit.get(k, t) for k in keys]
        keep = np.array([t - s <= (c.memory_low_keep_s if top < c.memory_low_top_m else c.memory_keep_s)
                         for s, top in zip(last, mem[:, 2].tolist())], bool)
        if self.forget_people and len(mem):
            gone = ((mem[:, 2] >= PEOPLE_TOP_M) & (np.hypot(mem[:, 0] - at[0], mem[:, 1] - at[1]) >= PEOPLE_MIN_D)
                    & (t - np.array(last) > PEOPLE_KEEP_S))
            keep = keep & ~gone
        self._last_hit = {k: s for k, s, ok in zip(keys, last, keep) if ok}
        return mem[keep]

    def turn_sides(self) -> tuple:
        """(left, right): HORIZONTAL radial distance from the body axis to the nearest obstacle cell ahead on each side (inf = none).
        For turns in place: a thing beside the robot reads centimetres "ahead" in the forward corridor although it is far to the side."""
        return radial_sides(self._cells[:, :2], self.cfg.cell_m)

    def _track_solid(self, live: np.ndarray, pose) -> None:
        """Cells fit for the route planner: seen LIVE, again and again for SOLID_AFTER_S, while the robot was NOT turning. Turning
        smeared one-off and remembered points into ghost obstacles beside goals (robot, 2026-12-14). The guard itself is unchanged."""
        if pose is None:
            return
        t = self.clock()
        was, self._solid_pose = self._solid_pose, (t, pose[2])
        if was is not None and t > was[0] and abs(math.remainder(pose[2] - was[1], 2.0 * math.pi)) / (t - was[0]) > TURNING_RAD_S:
            self._turned_at = t
        if t - self._turned_at < TURN_SETTLE_S:          # turning: learn nothing new, forget nothing
            self._solid = {k: (t - (last - first), t) for k, (first, last) in self._solid.items()}      # (no older either)
            return
        c, s = math.cos(pose[2]), math.sin(pose[2])
        odom = live[:, :2] @ np.array([[c, s], [-s, c]]) + (pose[0], pose[1]) if len(live) else np.zeros((0, 2))
        keys = {(int(i), int(j)) for i, j in np.floor(odom / 0.1).astype(np.int64).tolist()}
        solid = {k: v for k, v in self._solid.items() if t - v[1] <= SOLID_KEEP_S}
        for k in keys:
            first, last = solid.get(k, (t, t))
            solid[k] = (first if t - last <= SOLID_KEEP_S else t, t)
        self._solid = solid

    def obstacle_points(self, within_m: float = 3.0) -> list:
        """[(x, y), ...] odom positions of the SOLID cells (see _track_solid) near the robot, for the route planner, which only has
        the lidar map and so led the robot up to things only the depth camera sees."""
        pose = self._pose
        if pose is None or self._stamp is None:
            return []
        pts = [((i + 0.5) * 0.1, (j + 0.5) * 0.1) for (i, j), (first, last) in self._solid.items() if last - first >= SOLID_AFTER_S]
        return [p for p in pts if math.hypot(p[0] - pose[0], p[1] - pose[1]) <= within_m]

    def body_cells(self, limit: int = 1500) -> list:
        """The obstacle cells in the body frame, nearest 1500, as [[x, y], ...] (for the arc check in the control process)."""
        c = np.asarray(self._cells, dtype=float)[:, :2] if len(self._cells) else np.zeros((0, 2))      # cells are (x, y, z)
        if len(c) > limit:
            c = c[np.argsort(np.hypot(c[:, 0], c[:, 1]))[:limit]]
        return np.round(c, 3).tolist()

    def snapshot(self) -> tuple:
        """(oldest input stamp or None, forward reading, rear reading)."""
        if self._stamp is None:
            return None, None, None
        return self._stamp, corridor_distance(self._cells, 1, self.cfg)[0], corridor_distance(self._cells, -1, self.cfg)[0]

    def __call__(self, direction: int) -> float | None:
        """Update and read in the caller's thread (tests, offline use)."""
        self.update()
        stamp, fwd, rear = self.snapshot()
        return None if stamp is None else (fwd if direction >= 0 else rear)

    def view3d(self, max_points: int = 12000, cell: float = 0.03) -> dict:
        """For the operator page, the same keys as LidarDistance.view3d. Read-only."""
        c, cells, pts, own, stamp = self.cfg, self._cells, self._points, self._own, self._stamp
        zone = {"half_width": c.half_width, "z_min": c.z_min, "z_max": c.z_max, "min_range": 0.0, "max_range": c.max_range,
                "min_hits": c.cell_min_points}
        age = None if stamp is None else self.clock() - stamp
        out = {"scan": True, "age_s": 0.0 if age is None else round(float(age), 3), "stale": stamp is None or age > c.max_age_s,
               "n_points": int(len(pts)), "zone": zone, "guard": self.info}
        cm = lambda a: np.round(a * 100).astype(int).tolist()
        for name, d in (("fwd", 1), ("rear", -1)):
            dist, hit = corridor_distance(cells, d, c)
            used = [] if hit is None else cm(hit[None])
            out[name] = {"distance": None if out["stale"] or math.isinf(dist) else round(dist, 3), "hits": used, "used": used}
        out["ignored_near"], out["ignored_near_count"] = cm(own[:: max(1, len(own) // 80)][:80]), int(len(own))
        if len(pts):
            _, first = np.unique(np.floor(pts / max(1e-3, cell)).astype(np.int64), axis=0, return_index=True)
            pts = pts[np.sort(first)]
            pts = pts[:: max(1, len(pts) // max_points + 1)]
        out["points"], out["points_cm"] = np.round(pts * 100).astype(int).ravel().tolist(), True
        out["cells"] = cm(cells[:1500])
        return out


class GuardWorker:
    """Runs FootprintGuard.update() in its own thread; the control loop only reads the last result.

    None (the stage stops) when there is no result, the thread died or raised, the inputs behind the result are older than
    max_input_age_s, or the result itself is older than max_result_age_s. A last good value is never kept alive."""

    @property
    def guide_side(self):
        return self.guard.guide_side

    @guide_side.setter
    def guide_side(self, v):
        self.guard.guide_side = v

    @property
    def forget_people(self):
        return self.guard.forget_people

    @forget_people.setter
    def forget_people(self, v):
        self.guard.forget_people = v

    @property
    def person(self):
        return self.guard.person

    @person.setter
    def person(self, v):
        self.guard.person = v

    def __init__(self, guard: FootprintGuard, rate_hz: float = 10.0, max_input_age_s: float = 0.45, max_result_age_s: float = 0.3):
        self.guard, self.period = guard, 1.0 / rate_hz
        self.max_input_age_s, self.max_result_age_s = max_input_age_s, max_result_age_s
        self._result: tuple | None = None                # (computed at, input stamp, forward, rear): replaced whole
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def step(self) -> None:
        try:
            gen = self.guard.generation
            self.guard.update()
            stamp, fwd, rear = self.guard.snapshot()
            self._result = None if stamp is None else (self.guard.clock(), stamp, fwd, rear, gen)
            self._sides = self.guard.turn_sides()
            self._odom = self.guard.obstacle_points()
            self._body = self.guard.body_cells()
            self.error = None
        except Exception as e:  # noqa: BLE001 - any failure means no reading
            self._result, self.error = None, f"{type(e).__name__}: {e}"

    def start(self) -> "GuardWorker":
        def run():
            while not self._stop.is_set():
                t = time.monotonic()
                self.step()
                self._stop.wait(max(0.005, self.period - (time.monotonic() - t)))
        self._thread = threading.Thread(target=run, daemon=True, name="footprint-guard")
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2.0)

    def __call__(self, direction: int) -> float | None:
        r = self._result
        if r is None or r[4] != self.guard.generation:
            return None
        now = self.guard.clock()
        if now - r[0] > self.max_result_age_s or now - r[1] > self.max_input_age_s:
            return None
        return r[2] if direction >= 0 else r[3]

    def obstacle_points(self) -> list:
        """FootprintGuard.obstacle_points of the current result ([] without a fresh reading)."""
        return [] if self(1) is None else getattr(self, "_odom", [])

    def near_cells(self) -> list:
        """The obstacle cells [x, y] (body frame) of the current result; [] without a fresh reading."""
        return [] if self(1) is None else self.guard.body_cells()

    def turn_sides(self) -> tuple | None:
        """FootprintGuard.turn_sides of the current result, or None without a fresh reading."""
        return None if self(1) is None else getattr(self, "_sides", None)

    def arc_distance(self, vx: float, vy: float, wz_list, lag_s: float = 1.3, extra_half_m: float = 0.05, wz_min: float = 0.05) -> float | None:
        """Distance along the commanded path (turn included) from the current result's cells; None without a fresh reading."""
        if self(1) is None:
            return None
        from .arc_corridor import arc_distance
        c = self.guard.cfg
        return arc_distance(np.asarray(getattr(self, "_body", []), dtype=float).reshape(-1, 2), vx, vy, wz_list, half_width=c.half_width,
                            max_range=c.max_range, cell_m=c.cell_m, lag_s=lag_s, extra_half_m=extra_half_m, wz_min=wz_min)

    def view3d(self, max_points: int = 12000, cell: float = 0.03) -> dict:
        return self.guard.view3d(max_points, cell)

    def clear_memory(self) -> None:
        self.guard.clear_memory()

    def why(self, direction: int = 1) -> str | None:
        """Why there is no reading (ObstacleStage status)."""
        if self(direction) is not None:
            return None
        reason = self.guard.info.get("reason")
        return self.error or (reason if reason != "ok" else "result too old")


class DepthPoints:
    """Adapter: a BLOCKING depth camera source (latest() waits for a frame, e.g. RealSenseSource) as a non-blocking body-frame point source.
    One thread owns the camera; the autonomy loop must not read the same pipeline. The mount height must make the body frame ground
    referenced, as for the lidar."""

    class _Frame:
        def __init__(self, stamp, points):
            self.stamp, self.points = stamp, points

    def __init__(self, source, stride: int = 4, max_range: float = 3.0, start: bool = True, reopen=None, stall_s: float = 4.0,
                 retry_s: float = 15.0, clock=time.monotonic):
        self.source, self.stride, self.max_range = source, int(stride), float(max_range)
        # reopen: () -> a new camera source. A camera that stops delivering is closed and opened again (operator, 2026-12-14: it
        # stayed silent for 105 s and the guard held the robot until the page was restarted). None = never.
        self.reopen, self.stall_s, self.retry_s, self.clock = reopen, float(stall_s), float(retry_s), clock
        self._fresh_at, self._next_try, self.reopens = clock(), 0.0, 0
        self._frame = None
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread = None
        if start:
            self._thread = threading.Thread(target=self._run, daemon=True, name="footprint-depth")
            self._thread.start()

    def capture(self) -> None:
        """Read one frame (blocks as long as the camera does)."""
        from ..pipeline.perception.sensing import depth_to_points

        f = self.source.latest()
        self.raw = f                              # (rgb, depth): the task stack's camera when the guard owns the device
        if isinstance(f, tuple):                 # sensors/hub camera: (rgb, depth)
            f = f[1]
        if f is not None and (self._frame is None or f.stamp != self._frame.stamp):
            self._frame = self._Frame(f.stamp, depth_to_points(f, max_range=self.max_range, stride=self.stride))
            self._fresh_at = self.clock()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.capture()
                self.error = None
                self._stop.wait(0.02)
            except Exception as e:  # noqa: BLE001 - the frame goes stale and the guard stops
                self.error = f"{type(e).__name__}: {e}"
                self._stop.wait(0.2)
            self.revive()

    def revive(self) -> None:
        """Open a silent camera again (in the camera's own thread: the guard keeps answering, and stays stopped, meanwhile)."""
        now = self.clock()
        if self.reopen is None or self._stop.is_set() or now - self._fresh_at < self.stall_s or now < self._next_try:
            return
        self._next_try = now + self.retry_s
        print(f"depth camera silent for {now - self._fresh_at:.0f} s: opening it again")
        try:
            getattr(self.source, "close", lambda: None)()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.source = self.reopen()
            self.reopens += 1
        except Exception as e:  # noqa: BLE001 - tried again after retry_s
            self.error = f"{type(e).__name__}: {e}"

    def latest(self):
        return self._frame

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(6.0)          # the camera must not be closed under a thread still reading it (a frame wait is at most 5 s)
