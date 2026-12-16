"""Live map for the operator UI: a voxelized lidar map, the DLIO pose and trail, and the pose feed of the navigation module.

    lidar.latest() (body frame) + localizer.estimate() (odom frame) -> MapView (voxel set) -> /api/map -> canvas in the UI

Why voxels: the Livox streams ~20k points per scan. Every scan is moved into the odom frame, snapped to a 10 cm grid and
merged into a set of occupied voxels (a few thousand for a room), so the UI receives a small, constant-size payload and
the map accumulates while the robot moves. The map is for the operator's eyes: it is not used for safety decisions.

MapService is the only thread: it reads the sources at a few Hz, feeds the map, and (when the localizer is healthy)
hands the pose to the navigation module (`external_pose`), so a goal clicked in the map is followed against the SAME
pose the map shows, not against dead reckoning.
"""

from __future__ import annotations

import math
import threading
import time

import numpy as np

SELF_RADIUS_M = 0.35        # body-frame returns closer than this (xy) are the robot itself
CONFIRM_WITHIN_S = 1.0       # confirm_scans: the second hit must come within this (minutes-apart strays used to count)
LIDAR_HEIGHT_M = 1.24        # where the rays start, above the floor (config/sensor_mounts.yaml)
ERASE_BIN_DEG, ERASE_MARGIN_M, ERASE_RANGE_M = 1.5, 0.2, 8.0   # a cell is erased when all returns in its direction pass this far beyond it
ERASE_QUIET_S = 0.6          # ... and it was not hit for this long
STALE_S, STALE_RADIUS_M, STALE_TOP_M = 2.0, 3.0, 0.4   # forget_stale: unseen this long, this near the robot, at least this tall
ERASE_FLOOR_S = 3.0          # the floor under a cell is seen and the cell was not hit for this long: nothing stands there any more
MAX_SCAN_AGE_POSE_S = 0.3   # a scan is only merged when the pose is this close in time (both stamped on arrival)


def unique_voxels(v: np.ndarray) -> np.ndarray:
    """np.unique(v, axis=0) for (N, 3) voxel indices, several times faster: one integer per voxel (+-2^20 cells = +-100 km at 10 cm)."""
    off = 1 << 20
    key = ((v[:, 0] + off) << 42) | ((v[:, 1] + off) << 21) | (v[:, 2] + off)
    key.sort()
    key = key[np.r_[True, key[1:] != key[:-1]]]
    m = (1 << 21) - 1
    return np.stack([(key >> 42) - off, ((key >> 21) & m) - off, (key & m) - off], axis=1).astype(np.int32)


def level_to_floor(p: np.ndarray, cell: float = 0.5) -> np.ndarray:
    """Body-frame points (z up from the ground) with the floor plane found in this scan subtracted from z. Unchanged when no
    trustworthy floor is found (too few cells, more than 8 degrees, or more than 0.2 m off)."""
    m = (np.abs(p[:, 2]) < 0.3) & (np.hypot(p[:, 0], p[:, 1]) < 4.0)
    q = p[m]
    if len(q) < 100:
        return p
    key = np.floor(q[:, :2] / cell).astype(np.int64) @ np.array([1000, 1])
    order = np.lexsort((q[:, 2], key))
    low = q[order[np.r_[True, np.diff(key[order]) != 0]]]                       # the lowest point of every cell
    use = np.abs(low[:, 2] - np.median(low[:, 2])) < 0.15
    coef = None
    for _ in range(4):
        if use.sum() < 20:
            return p
        a = np.c_[low[use, :2], np.ones(use.sum())]
        coef = np.linalg.lstsq(a, low[use, 2], rcond=None)[0]
        use = np.abs(low[:, 2] - (low[:, :2] @ coef[:2] + coef[2])) < 0.06
    if math.hypot(coef[0], coef[1]) > math.tan(math.radians(8.0)) or abs(coef[2]) > 0.2:
        return p
    out = p.copy()
    out[:, 2] -= p[:, :2] @ coef[:2] + coef[2]
    return out


class MapView:
    def __init__(self, voxel: float = 0.10, max_voxels: int = 120000, max_range: float = 15.0, trail_step: float = 0.05,
                 trail_max: int = 4000, keep_s: float | None = None, level_floor: bool = False, see_through: bool = False,
                 confirm_scans: int = 1, erase_scans: int = 2):
        if not (voxel > 0 and max_voxels >= 100 and max_range > 0 and trail_step > 0 and trail_max >= 10):
            raise ValueError("bad MapView parameters")
        self.voxel, self.max_voxels, self.max_range = float(voxel), int(max_voxels), float(max_range)
        self.trail_step, self.trail_max = float(trail_step), int(trail_max)
        self.keep_s, self.level_floor, self._expired_at = keep_s, bool(level_floor), -math.inf
        # see_through: erase cells above the floor that this scan's rays went through. confirm_scans = 2: a cell above the floor counts
        # only when a second scan hits it too (one stray return painted the costmap red, 2026-12-14). Floor cells count at once.
        self.see_through, self.confirm = bool(see_through), int(confirm_scans)
        self.erase_scans = int(erase_scans)                 # this many scans in a row must see through a cell to erase it
        self._pending: dict[tuple[int, int, int], float] = {}
        self.erased = 0
        self.forget_stale = False      # page switch (operator, 2026-12-16): see drop_stale
        self._doubt: dict[tuple[int, int, int], int] = {}   # scans in a row that passed through the cell (sparse lidar)
        self._lock = threading.Lock()
        self._vox: dict[tuple[int, int, int], float] = {}   # voxel index -> stamp last seen
        self._version = 0
        self._cache: tuple[int, np.ndarray] | None = None   # (version, (N, 3) int array)
        self._pose: dict | None = None
        self._trail: list[tuple[float, float]] = []
        self.scans = 0

    # ---------------------------------------------------------------- writers (MapService thread)
    def update_pose(self, pose, stamp: float, healthy: bool = True, sigma_m: float | None = None) -> None:
        x, y, z = pose.position
        with self._lock:
            self._pose = {"x": x, "y": y, "z": z, "yaw": pose.yaw(), "stamp": stamp, "healthy": bool(healthy), "sigma_m": sigma_m}
            if healthy and (not self._trail or math.hypot(x - self._trail[-1][0], y - self._trail[-1][1]) >= self.trail_step):
                self._trail.append((x, y))
                if len(self._trail) > self.trail_max:
                    del self._trail[: len(self._trail) - self.trail_max]

    def add_scan(self, pose, points_body: np.ndarray, stamp: float) -> int:
        """Merge one body-frame scan taken at `pose` (body -> odom). Returns the number of voxels hit."""
        p = np.asarray(points_body, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) == 0:
            return 0
        r_xy = np.hypot(p[:, 0], p[:, 1])
        keep = (r_xy > SELF_RADIUS_M) & (np.linalg.norm(p, axis=1) < self.max_range) & np.isfinite(p).all(axis=1)
        p = p[keep]
        if len(p) == 0:
            return 0
        origin = np.array([0.0, 0.0, LIDAR_HEIGHT_M])
        if self.level_floor:
            # the scan's own floor becomes z = 0 and only the heading and position come from the localiser: its tilt and height errors
            # (and the lidar mount's) painted far floor as obstacle (robot, 2026-12-11)
            both = level_to_floor(np.vstack([p, origin]))      # (the origin moves with the points; too high to count as floor)
            p, origin = both[:-1], both[-1]
            c, s = math.cos(pose.yaw()), math.sin(pose.yaw())
            # NOT the localiser's height: it wanders (-0.2 .. +0.13 m on the robot), which stacked floors into obstacles
            turn, move = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).T, np.array([pose.position[0], pose.position[1], 0.0])
            world, origin = p @ turn + move, origin @ turn + move
        else:
            turn, move = pose.rotation_matrix().T, np.asarray(pose.position)
            world, origin = p @ turn + move, origin @ turn + move
        idx = unique_voxels(np.floor(world / self.voxel).astype(np.int64))
        gone = self._passed_through(origin, world) if self.see_through else []
        floor = {(ix, iy) for ix, iy, iz in idx.tolist() if iz < 1} if self.see_through else set()
        with self._lock:
            if floor:
                gone += [k for k, t in self._vox.items() if k[2] >= 1 and (k[0], k[1]) in floor and stamp - t >= ERASE_FLOOR_S]
            # counted since the last HIT, not in a row: the lidar's sparse scan often has no ray that way, which restarted the count and left
            # a person who had gone standing in the costmap (robot, 2026-12-16)
            for key in set(gone):
                seen = self._vox.get(key)
                if seen is None or stamp - seen < ERASE_QUIET_S:
                    continue
                n = self._doubt.get(key, 0) + 1
                if n >= self.erase_scans:
                    del self._vox[key]
                    self._doubt.pop(key, None)
                    self.erased += 1
                else:
                    self._doubt[key] = n
            if len(self._doubt) > 20000:
                self._doubt = {k: n for k, n in self._doubt.items() if k in self._vox}
            for ix, iy, iz in idx.tolist():
                key = (ix, iy, iz)
                self._doubt.pop(key, None)                  # hit: it is there
                first = None if key in self._vox else self._pending.pop(key, None)
                if self.confirm <= 1 or iz < 1 or key in self._vox or (first is not None and stamp - first <= CONFIRM_WITHIN_S):
                    self._vox[key] = stamp
                else:
                    self._pending[key] = stamp
            if len(self._pending) > 20000:                  # strays that were never seen again
                self._pending = {k: t for k, t in self._pending.items() if stamp - t <= 5.0}
            if self.keep_s is not None and stamp - self._expired_at >= min(10.0, max(1.0, self.keep_s / 15.0)):    # a rolling picture: forget what was not seen lately
                self._expired_at = stamp
                self._vox = {k: t for k, t in self._vox.items() if stamp - t <= self.keep_s}
            if len(self._vox) > self.max_voxels:           # drop the oldest 10 %
                cut = sorted(self._vox.values())[len(self._vox) // 10]
                self._vox = {k: t for k, t in self._vox.items() if t > cut}
            self._version += 1
            self.scans += 1
        return len(idx)

    def _passed_through(self, origin: np.ndarray, world: np.ndarray) -> list:
        """Keys of the cells above the floor that this scan's rays went through (the depth guard's rule, nav/footprint_guard.py)."""
        from humanoid_arc_bme.onboard.nav.footprint_guard import ray_index, seen_through

        with self._lock:
            keys = [k for k in self._vox if k[2] >= 1]
        if not keys:
            return []
        cells = (np.array(keys, dtype=np.float64) + 0.5) * self.voxel
        near = np.flatnonzero(np.hypot(cells[:, 0] - origin[0], cells[:, 1] - origin[1]) <= ERASE_RANGE_M)
        if not len(near):
            return []
        through = seen_through(cells[near], origin, ray_index(origin, world, ERASE_BIN_DEG), ERASE_BIN_DEG, ERASE_MARGIN_M)
        return [keys[i] for i in near[through].tolist()]

    def arrays(self) -> tuple:
        """(voxel indices (N, 3), stamps (N,), pose or None): a consistent copy for the costmap view (web thread)."""
        with self._lock:
            keys, stamps = list(self._vox.keys()), list(self._vox.values())
            pose = dict(self._pose) if self._pose else None
        idx, stamps = np.array(keys, dtype=np.int32).reshape(-1, 3), np.array(stamps, dtype=np.float64)
        if self.forget_stale and pose is not None and len(idx):
            keep = self.drop_stale(idx, stamps, (pose["x"], pose["y"]))
            idx, stamps = idx[keep], stamps[keep]
        return idx, stamps, pose

    def set_forget_stale(self, on: bool) -> None:
        self.forget_stale = bool(on)

    def drop_stale(self, idx: np.ndarray, stamps: np.ndarray, xy) -> np.ndarray:
        """Which cells stay for the route planner and the costmap. A floor column near the robot that reaches STALE_TOP_M and had no
        hit for STALE_S is gone (someone who walked off, a stray return). "Now" is the newest hit, so a silent lidar forgets nothing.
        The floor itself stays. The obstacle guard has its own memory and is not touched."""
        from .planner2d import floor_height

        z = (idx[:, 2] + 0.5) * self.voxel
        near = np.hypot((idx[:, 0] + 0.5) * self.voxel - xy[0], (idx[:, 1] + 0.5) * self.voxel - xy[1]) <= STALE_RADIUS_M
        if not near.any():
            return np.ones(len(idx), dtype=bool)
        above = z - floor_height(z, near, self.voxel) >= 0.15
        _, col = np.unique(idx[:, :2], axis=0, return_inverse=True)
        col = col.ravel()
        newest, top = np.full(col.max() + 1, -np.inf), np.full(col.max() + 1, -np.inf)
        np.maximum.at(newest, col[above], stamps[above])
        np.maximum.at(top, col[above], z[above])
        floor = floor_height(z, near, self.voxel)
        gone = (top - floor >= STALE_TOP_M) & (stamps.max() - newest > STALE_S)
        return ~(above & near & gone[col])

    def clear(self) -> None:
        with self._lock:
            self._vox.clear()
            self._pending.clear()
            self._doubt.clear()
            self._trail.clear()
            self._version += 1

    # ---------------------------------------------------------------- reader (web thread)
    def snapshot(self, since_version: int = -1, radius: float = 12.0, max_points: int = 6000, trail_points: int = 600) -> dict:
        """JSON-friendly view. `pts` is a flat [ix, iy, iz, ...] list of voxel indices (multiply by `voxel` for metres, odom
        frame), at most `max_points` (half the nearest ones, half an even sample of the rest within `radius`). If nothing changed since `since_version`, `pts` is omitted."""
        with self._lock:
            pose = dict(self._pose) if self._pose else None
            trail = list(self._trail)
            version, n = self._version, len(self._vox)
            arr = None
            if version != since_version and max_points > 0:     # 0 = pose and trail only: listing the voxels holds the interpreter
                if self._cache is None or self._cache[0] != version:
                    self._cache = (version, np.array(list(self._vox.keys()), dtype=np.int32).reshape(-1, 3))
                arr = self._cache[1]
        out = {"version": version, "voxel": self.voxel, "voxels": n, "scans": self.scans, "pose": pose}
        if len(trail) > trail_points:
            step = len(trail) / trail_points
            trail = [trail[int(i * step)] for i in range(trail_points)] + [trail[-1]]
        out["trail"] = [[round(x, 3), round(y, 3)] for x, y in trail]
        if arr is not None:
            if pose is not None and len(arr):
                c = np.array([pose["x"], pose["y"]]) / self.voxel
                d = np.hypot(arr[:, 0] - c[0], arr[:, 1] - c[1])
                near = np.flatnonzero(d <= radius / self.voxel)
                if len(near) > max_points:
                    # half the budget: the nearest points (detail around the robot); half: an even sample of all the rest, so the room
                    # stays visible (nearest-only shrank the drawing to a ring around the robot as the map filled up)
                    near = near[np.argsort(d[near], kind="stable")]
                    close, rest = near[: max_points // 2], near[max_points // 2:]
                    near = np.concatenate([close, rest[np.linspace(0, len(rest) - 1, max_points - len(close)).astype(int)]])
                arr = arr[near]
            elif len(arr) > max_points:
                arr = arr[:max_points]
            out["pts"] = arr.reshape(-1).tolist()
        return out


# Walking sways the heading past 0.2 rad/s all the time: the map (and costmap) updated only 43 % of the walking time. At 0.45 rad/s with
# 0.2 s settle it is 83 % (run of 2026-12-16); real turns (0.5 rad/s) are still left out. Slight smear is possible; see_through erases it.
TURNING_RAD_S, TURN_SETTLE_S = 0.45, 0.2


POSE_JUMP_M = 0.2            # a larger step between two estimates less than 0.5 s apart: the localiser jumped


class MapService:
    """Polls lidar + localizer, feeds the MapView, and gives the pose to the navigation module."""

    def __init__(self, view: MapView, lidar=None, localizer=None, nav=None, nav_lock=None, hz: float = 5.0, clock=time.monotonic, tilt_fn=None):
        if not hz >= 1.0:
            raise ValueError("hz >= 1")
        self.view, self.lidar, self.localizer, self.nav, self.nav_lock = view, lidar, localizer, nav, nav_lock
        self.period, self.clock = 1.0 / hz, clock
        self.tilt_fn = tilt_fn                   # () -> (waist angles, roll, pitch, pelvis height) or None
        self._last_scan = None
        self._prev_yaw: tuple | None = None      # (stamp, yaw) of the previous estimate
        self._turned_at = -math.inf
        self._prev_at: tuple | None = None       # (stamp, x, y)
        self.jumps = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_error = ""
        self.pose_fixes = 0

    def _level(self, points):
        """The scan with the measured waist and pelvis tilt taken out (what the depth guard does): the floor stays level when the robot
        leans. Without a fresh robot state the points are used as they are (the floor fit in add_scan still levels them)."""
        tilt = self.tilt_fn() if self.tilt_fn is not None else None
        if tilt is None:
            return points
        from humanoid_arc_bme.onboard.pipeline.perception.ground import gravity_align
        from humanoid_arc_bme.onboard.sensors.self_model import waist_correct

        waist, roll, pitch, height = tilt
        return gravity_align(waist_correct(points, waist, height), roll, pitch)

    def tick(self) -> None:
        """One cycle. Never raises."""
        try:
            now = self.clock()
            est = self.localizer.estimate(now) if self.localizer is not None else None
            if est is None:
                return
            sigma = math.sqrt(max(0.0, est.variance[0])) if est.variance and est.variance[0] < 1e5 else None
            self.view.update_pose(est.pose, est.stamp, est.healthy, sigma)
            if est.healthy and self.nav is not None and hasattr(self.nav, "external_pose"):
                p = est.pose
                if self.nav_lock is not None:
                    with self.nav_lock:
                        self.nav.external_pose(est.stamp, p.position[0], p.position[1], p.yaw())
                else:
                    self.nav.external_pose(est.stamp, p.position[0], p.position[1], p.yaw())
                self.pose_fixes += 1
            if est.healthy:
                at = (est.stamp, est.pose.position[0], est.pose.position[1])
                was, self._prev_at = self._prev_at, at
                if was is not None and 0 < at[0] - was[0] < 0.5 and math.hypot(at[1] - was[1], at[2] - was[2]) > POSE_JUMP_M:
                    # everything mapped so far sits offset from what comes next: ghost walls (robot, 2026-12-14). Start over.
                    self.view.clear()
                    self.jumps += 1
                    self._turned_at = est.stamp          # and let the estimate settle before mapping again
            if self._prev_yaw is not None and est.stamp > self._prev_yaw[0]:
                if abs(math.remainder(est.pose.yaw() - self._prev_yaw[1], 2 * math.pi)) / (est.stamp - self._prev_yaw[0]) > TURNING_RAD_S:
                    self._turned_at = est.stamp
            self._prev_yaw = (est.stamp, est.pose.yaw())
            frame = self.lidar.latest() if self.lidar is not None else None
            if est.stamp - self._turned_at < TURN_SETTLE_S:
                return                           # while turning, scan and pose do not line up: walls smeared over free floor
            if (frame is not None and est.healthy and frame.stamp != self._last_scan
                    and abs(frame.stamp - est.stamp) <= MAX_SCAN_AGE_POSE_S):
                self._last_scan = frame.stamp
                self.view.add_scan(est.pose, self._level(frame.points), frame.stamp)
        except Exception as exc:  # noqa: BLE001 - the map is advisory; a fault must not reach the control path
            self.last_error = f"{type(exc).__name__}: {exc}"

    def _run(self) -> None:
        while not self._stop.wait(self.period):
            self.tick()

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="mapview", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
