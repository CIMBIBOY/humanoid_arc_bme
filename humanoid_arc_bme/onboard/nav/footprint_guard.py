"""Obstacle distance source that sees LOW objects and ignores the robot's OWN arms and legs. numpy + the URDF only.

Why (robot, 2026-12): the lidar-only guard (nav/lidar_distance.py) stopped for people and walls but missed boxes at the feet, because it
drops everything lower than z_min 0.2 m and closer than min_range 0.4 m (that blind radius stood in for a self filter), and the inverted
head lidar cannot see the floor closer than about 0.8 m at all. This source:
* fuses the lidar scan with the DOWN depth camera (which sees the floor near the feet);
* removes returns near the robot's own body, computed from the MEASURED joints (legs by URDF forward kinematics, arms by
  sensors/self_model.arm_points), instead of blinding a 0.4 m radius;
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

import math
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..g1_layout import LEFT_LEG_JOINTS, RIGHT_LEG_JOINTS, WAIST_JOINTS
from ..manipulation.kinematics import DEFAULT_URDF
from ..pipeline.perception.ground import gravity_align
from ..sensors.self_model import arm_points, waist_correct

_PREFIX = "g1_29dof_with_hand_rev_1_0_"


@dataclass(frozen=True)
class FootprintConfig:
    half_width: float = 0.35          # m, corridor around the travel direction
    z_min: float = 0.06               # m above the seen floor: lower is floor / noise
    z_max: float = 1.3
    max_range: float = 3.0
    cell_m: float = 0.05              # horizontal cell; a cell is an obstacle with >= cell_min_points returns
    cell_min_points: int = 3
    leg_radius: float = 0.11          # m around the leg skeleton (thigh, shin, foot)
    arm_radius: float = 0.12          # m around the arm skeleton incl. the hand (Dex3 reaches ~0.16 m)
    core_radius: float = 0.18         # m: vertical cylinder around the body axis (torso, pelvis)
    pelvis_height_m: float = 0.78
    floor_window_m: float = 0.15      # points this close to z = 0 (levelled) vote for the floor height
    floor_clamp_m: float = 0.04       # the floor correction is limited: a platform must never become "the floor"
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
    forget_m: float = 4.0             # cells this far from the robot are dropped
    pose_jump_m: float = 0.2          # a larger step between two updates: localisation jumped
    pose_jump_rad: float = 0.25       # the same for the heading


# ------------------------------------------------------------------ own body
@lru_cache(maxsize=1)
def _urdf_chains(path: str = str(DEFAULT_URDF)) -> dict:
    """child link -> (parent link, joint name, kind, origin xyz, origin rotation, axis)."""
    out = {}
    for j in ET.parse(path).getroot().findall("joint"):
        o, a = j.find("origin"), j.find("axis")
        xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
        r, p, y = (float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split())
        cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
        R = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                      [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                      [-sp, cp * sr, cp * cr]])
        axis = np.array([float(v) for v in (a.get("xyz") if a is not None else "1 0 0").split()])
        out[j.find("child").get("link")] = (j.find("parent").get("link"), j.get("name"), j.get("type"), xyz, R, axis)
    return out


def link_pose(link: str, joints: dict) -> tuple[np.ndarray, np.ndarray]:
    """(rotation, position) of a URDF link in the pelvis frame for the measured joints."""
    chains, path, cur = _urdf_chains(), [], _PREFIX + link
    while cur in chains:
        path.append(chains[cur])
        cur = chains[cur][0]
    R, t = np.eye(3), np.zeros(3)
    for _parent, name, kind, xyz, Ro, axis in reversed(path):
        t = t + R @ xyz
        R = R @ Ro
        if kind != "fixed":
            q = float(joints.get(name, 0.0))
            x, y, z = axis / np.linalg.norm(axis)
            c, s = math.cos(q), math.sin(q)
            R = R @ np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                              [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                              [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])
    return R, t


def _segment(a: np.ndarray, b: np.ndarray, step: float = 0.04) -> list:
    n = max(1, int(math.ceil(float(np.linalg.norm(b - a)) / step)))
    return [a + (b - a) * (i / n) for i in range(n + 1)]


def leg_points(joints: dict | None, pelvis_height_m: float) -> np.ndarray:
    """Skeleton points of both legs and feet in the ground-referenced body frame; empty (0, 3) when leg joints are missing."""
    if not joints or any(n not in joints for n in LEFT_LEG_JOINTS + RIGHT_LEG_JOINTS):
        return np.zeros((0, 3))
    out: list = []
    for side in ("left", "right"):
        hip = link_pose(f"{side}_hip_yaw_link", joints)[1]
        knee = link_pose(f"{side}_knee_link", joints)[1]
        Ra, ankle = link_pose(f"{side}_ankle_roll_link", joints)
        start = link_pose(f"{side}_hip_pitch_link", joints)[1]
        for a, b in ((start, hip), (hip, knee), (knee, ankle)):
            out += _segment(a, b)
        heel, toe = ankle + Ra @ np.array([-0.05, 0.0, -0.03]), ankle + Ra @ np.array([0.13, 0.0, -0.03])
        out += _segment(heel, toe)
    p = np.asarray(out, float)
    p[:, 2] += float(pelvis_height_m)
    return p


def _near_any(points: np.ndarray, skeleton: np.ndarray, radius: float) -> np.ndarray:
    """Boolean mask: point within `radius` of any skeleton point. Chunked; a bounding box first keeps it cheap."""
    near = np.zeros(len(points), dtype=bool)
    if len(points) == 0 or len(skeleton) == 0:
        return near
    lo, hi = skeleton.min(axis=0) - radius, skeleton.max(axis=0) + radius
    idx = np.nonzero(np.all((points >= lo) & (points <= hi), axis=1))[0]
    for s in range(0, len(idx), 2000):
        k = idx[s:s + 2000]
        d2 = ((points[k, None, :] - skeleton[None, :, :]) ** 2).sum(axis=2).min(axis=1)
        near[k] = d2 <= radius * radius
    return near


def self_mask(points: np.ndarray, joints: dict | None, cfg: FootprintConfig) -> tuple[np.ndarray, bool]:
    """(mask of OWN-BODY returns, whether the joints were usable). `points` are in the body frame, ground referenced, NOT levelled."""
    legs = leg_points(joints, cfg.pelvis_height_m)
    arms = arm_points(joints, cfg.pelvis_height_m)
    if len(legs) == 0 or len(arms) == 0:
        return np.zeros(len(points), dtype=bool), False
    core = (np.hypot(points[:, 0], points[:, 1]) <= cfg.core_radius) & (points[:, 2] > 0.5 * cfg.pelvis_height_m)
    return core | _near_any(points, legs, cfg.leg_radius) | _near_any(points, arms, cfg.arm_radius), True


# ------------------------------------------------------------------ obstacle cells and distance
def floor_height(levelled: np.ndarray, cfg: FootprintConfig) -> float:
    """Small floor-height correction: a LOW percentile of the returns near z = 0, clamped to +-floor_clamp_m (0.0 with too few)."""
    z = levelled[:, 2]
    m = (np.abs(z) <= cfg.floor_window_m) & (np.hypot(levelled[:, 0], levelled[:, 1]) <= 2.0)
    if int(m.sum()) < 50:
        return 0.0
    return float(np.clip(np.percentile(z[m], 30), -cfg.floor_clamp_m, cfg.floor_clamp_m))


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

    def __init__(self, lidar, depth=None, joints_fn=None, attitude_fn=None, pose_fn=None, cfg: FootprintConfig = FootprintConfig(),
                 clock=time.monotonic):
        if lidar is None or joints_fn is None or attitude_fn is None:
            raise ValueError("FootprintGuard needs a lidar, joints_fn and attitude_fn")
        if cfg.require_depth and depth is None:
            raise ValueError("require_depth is set but there is no depth source")
        if cfg.memory and pose_fn is None:
            raise ValueError("the obstacle memory needs pose_fn (or set memory=False and accept that low objects vanish when close)")
        self.lidar, self.depth, self.cfg, self.clock = lidar, depth, cfg, clock
        self.joints_fn, self.attitude_fn, self.pose_fn = joints_fn, attitude_fn, pose_fn
        self._lock = threading.Lock()                   # update() (worker) against clear_memory() (operator)
        self.generation = 0                             # bumped by clear_memory: older results are void
        self._key: tuple | None = None
        self._points = np.zeros((0, 3))
        self._own = np.zeros((0, 3))
        self._cells = np.zeros((0, 3))                  # body frame: this update plus remembered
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
        if not joints or any(n not in joints for n in WAIST_JOINTS + LEFT_LEG_JOINTS + RIGHT_LEG_JOINTS):
            return self._fail("no joint state")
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
            if self._jumped:
                return self._fail("pose jumped: check around the robot, then clear the memory")
        key = tuple(f.stamp for _n, f in frames)
        if key == self._key:
            return
        t_work = time.perf_counter()
        ages = {name: round(1000 * (self.clock() - f.stamp)) for name, f in frames}      # input age when the work starts (ms)
        waist = [float(joints[n]) for n in WAIST_JOINTS]
        clouds, owns, floors, seen_floor, views = [], [], {}, [], []
        for name, f in frames:
            p = np.asarray(f.points, float).reshape(-1, 3)
            p = p[np.isfinite(p).all(axis=1)]
            if len(p) < c.min_points:
                return self._fail(f"{name}: blind ({len(p)} returns)")
            p = waist_correct(p, waist, c.pelvis_height_m)
            p = p[np.hypot(p[:, 0], p[:, 1]) <= c.max_range + 0.5]
            own, ok = self_mask(p, joints, c)
            if not ok:
                return self._fail("arm joints missing: own body cannot be masked")
            owns.append(p[own])
            origin = waist_correct(np.array([c.lidar_origin if name == "lidar" else c.depth_origin], float), waist, c.pelvis_height_m)
            origin = gravity_align(origin, float(att[0]), float(att[1]))[0]
            everything = gravity_align(p, float(att[0]), float(att[1]))     # the robot's own body blocks the view too
            p = gravity_align(p[~own], float(att[0]), float(att[1]))
            fz = floor_height(p, c)                                       # per sensor: their mounts are calibrated separately
            p = p - np.array([0.0, 0.0, fz])
            views.append((origin - np.array([0.0, 0.0, fz]), everything - np.array([0.0, 0.0, fz])))
            floor = p[np.abs(p[:, 2]) < c.z_min]
            if len(floor) < c.min_points // 4 and int((p[:, 2] >= c.z_min).sum()) < c.min_points:
                return self._fail(f"{name}: blind (neither floor nor surfaces seen)")
            floors[name] = round(fz, 3)
            clouds.append(p)
            seen_floor.append(floor)
        p = np.vstack(clouds)
        cells = obstacle_cells(p, 0.0, c)
        if c.memory:
            cells = self._remember(cells, np.vstack(seen_floor), pose, views)
            self._pose = pose
        self._points, self._own, self._cells = p, np.vstack(owns), cells
        self._stamp, self._key = min(key), key
        self.info = {"reason": "ok", "floor_z": floors, "own_returns": int(len(self._own)), "cells": int(len(cells)),
                     "remembered": int(len(self._mem))}
        self.info.update(input_age_ms=ages, update_ms=round(1000 * (time.perf_counter() - t_work)))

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
            mem = mem[(mem[:, 3] < c.free_frames) & (np.hypot(mem[:, 0] - x, mem[:, 1] - y) <= c.forget_m)]
        keep = np.hypot(now_cells[:, 0], now_cells[:, 1]) > c.memory_keepout_m
        add = np.c_[odom_now[keep], now_cells[keep, 2], np.zeros(int(keep.sum()))]
        if len(add):
            mem = mem[~np.isin(_cell_keys(mem[:, :2], res), _cell_keys(add[:, :2], res))] if len(mem) else mem
            mem = np.vstack([mem, add])
        self._mem = mem
        old = mem[~np.isin(_cell_keys(mem[:, :2], res), _cell_keys(odom_now, res))] if len(mem) else mem
        if not len(old):
            return now_cells
        body = (old[:, :2] - (x, y)) @ R
        return np.vstack([now_cells, np.c_[body, old[:, 2]]])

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

    def __init__(self, source, stride: int = 4, max_range: float = 3.0, start: bool = True):
        self.source, self.stride, self.max_range = source, int(stride), float(max_range)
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
        if isinstance(f, tuple):                 # sensors/hub camera: (rgb, depth)
            f = f[1]
        if f is not None and (self._frame is None or f.stamp != self._frame.stamp):
            self._frame = self._Frame(f.stamp, depth_to_points(f, max_range=self.max_range, stride=self.stride))

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.capture()
                self.error = None
                self._stop.wait(0.02)
            except Exception as e:  # noqa: BLE001 - the frame goes stale and the guard stops
                self.error = f"{type(e).__name__}: {e}"
                self._stop.wait(0.2)

    def latest(self):
        return self._frame

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(6.0)          # the camera must not be closed under a thread still reading it (a frame wait is at most 5 s)
