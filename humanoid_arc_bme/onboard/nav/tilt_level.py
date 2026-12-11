"""Level lidar scans while walking: the lidar sits on the torso, which rolls and pitches with every step (2026-12-11 log: waist roll up to
14 deg), so a flat floor rose into the obstacle band. Torso tilt = pelvis IMU quaternion + waist yaw, roll, pitch joints (G1 chain order).
Only tilt is removed (the smallest rotation that puts gravity on +z), the heading is kept, so the map still matches the localiser's yaw.
Without a fresh robot state the scan is passed through unchanged, as before."""

from __future__ import annotations

import collections
import math
import threading
import time

import numpy as np

PIVOT = np.array([0.0, 0.0, 0.78])        # pelvis height above the ground, body frame
WINDOW_S = 0.12                           # a Livox scan is collected over 0.1 s: average the tilt over it


def _rot(axis: int, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    r = np.eye(3)
    r[i, i] = r[j, j] = c
    r[j, i], r[i, j] = s, -s
    return r


def torso_up(quat, waist_yaw: float, waist_roll: float, waist_pitch: float) -> np.ndarray:
    """World up, expressed in the torso frame. `quat` = (w, x, y, z), pelvis to world."""
    w, x, y, z = quat
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    up_pelvis = np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])
    return (_rot(2, waist_yaw) @ _rot(0, waist_roll) @ _rot(1, waist_pitch)).T @ up_pelvis


def level_rotation(up: np.ndarray) -> np.ndarray:
    """The smallest rotation taking `up` onto +z."""
    u = up / np.linalg.norm(up)
    v = np.cross(u, [0.0, 0.0, 1.0])
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1.0 + u[2])


def floor_slope_deg(p: np.ndarray) -> float | None:
    """Slope of the floor seen in this scan (lowest point per 0.5 m cell, plane fit), for the log only; None without enough floor."""
    q = p[(np.abs(p[:, 2]) < 0.5) & (np.hypot(p[:, 0], p[:, 1]) < 3.5)]
    if len(q) < 100:
        return None
    key = np.floor(q[:, :2] / 0.5).astype(np.int64) @ np.array([1000, 1])
    order = np.lexsort((q[:, 2], key))
    low = q[order[np.r_[True, np.diff(key[order]) != 0]]]
    use = np.abs(low[:, 2] - np.median(low[:, 2])) < 0.3
    for _ in range(4):
        if use.sum() < 12:
            return None
        coef = np.linalg.lstsq(np.c_[low[use, :2], np.ones(use.sum())], low[use, 2], rcond=None)[0]
        use = np.abs(low[:, 2] - (low[:, :2] @ coef[:2] + coef[2])) < 0.08
    return round(math.degrees(math.atan(math.hypot(coef[0], coef[1]))), 1)


class TorsoLeveler:
    MAX_TILT_DEG = 35.0                   # beyond this the robot is falling or lying: leave the scan alone

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._hist: collections.deque = collections.deque(maxlen=32)
        self._lock = threading.Lock()
        self.last: dict = {}
        self._next_slope = 0.0

    def update(self, now: float, state) -> None:
        """Control tick: remember where gravity is."""
        if state is None:
            return
        try:
            j = dict(zip(state.joint_names, state.joint_pos))
            up = torso_up(state.imu.quat, j["waist_yaw_joint"], j["waist_roll_joint"], j["waist_pitch_joint"])
        except (KeyError, ValueError, ZeroDivisionError):
            return
        if np.isfinite(up).all():
            with self._lock:
                self._hist.append((now, up))

    def __call__(self, points: np.ndarray) -> np.ndarray:
        now = self.clock()
        with self._lock:
            ups = [u for t, u in self._hist if 0.0 <= now - t <= WINDOW_S]
        if not ups or not len(points):
            self.last = {"levelled": False}
            return points
        up = np.mean(ups, axis=0)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, up[2] / np.linalg.norm(up)))))
        if tilt > self.MAX_TILT_DEG:
            self.last = {"levelled": False, "tilt_deg": round(tilt, 1)}
            return points
        out = (points - PIVOT) @ level_rotation(up).T + PIVOT
        last = {"levelled": True, "tilt_deg": round(tilt, 1)}
        if now >= self._next_slope:
            self._next_slope = now + 1.0
            last.update(floor_slope_raw_deg=floor_slope_deg(points), floor_slope_levelled_deg=floor_slope_deg(out), fresh=True)
        self.last = last
        return out
