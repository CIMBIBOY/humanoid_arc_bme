"""Navigation's own log in the run folder (nav.jsonl + nav_maps/): why the robot went where it went (2026-12-11: routes unlike the
goal and sideways drift could not be explained from the other logs).

  plan   every planning attempt: why, pose, goals, how far / which way the goal is, the route, whether it ends short, how long it took
  stop   a goal dropped, with the reason
  track  twice a second while a goal is active or the robot is told to walk: localiser pose and yaw, IMU yaw, commanded facing,
         command, distance from the route
  map    (nav_maps/goal_NNN.npz) the voxel map the first route of a goal was planned on, so the plan can be re-run offline

A logging failure never reaches navigation or control."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

TRACK_PERIOD_S = 0.5


def _deg(rad: float) -> float:
    return round(math.degrees(math.atan2(math.sin(rad), math.cos(rad))), 1)


def cross_track(path, x: float, y: float) -> float | None:
    """Distance (m) from (x, y) to the polyline `path`."""
    if not path or len(path) < 2:
        return None
    best = math.inf
    for (ax, ay), (bx, by) in zip(path, path[1:]):
        dx, dy = bx - ax, by - ay
        t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / max(dx * dx + dy * dy, 1e-9)))
        best = min(best, math.hypot(x - ax - t * dx, y - ay - t * dy))
    return round(best, 3)


class NavLog:
    def __init__(self, run_dir, mapview=None, wall=time.time):
        self.dir, self.mapview, self.wall = Path(run_dir), mapview, wall
        self._next_track = -math.inf
        self._maps = 0
        self.failed = 0

    def event(self, kind: str, row: dict) -> None:
        try:
            with open(self.dir / "nav.jsonl", "a") as fh:
                fh.write(json.dumps({"wall": round(self.wall(), 3), "event": kind, **row}) + "\n")
        except Exception:  # noqa: BLE001
            self.failed += 1

    def snapshot_map(self) -> str | None:
        if self.mapview is None:
            return None
        try:
            idx, stamps, _pose = self.mapview.arrays()
            self._maps += 1
            name = f"nav_maps/goal_{self._maps:03d}.npz"
            (self.dir / "nav_maps").mkdir(exist_ok=True)
            np.savez_compressed(self.dir / name, idx=idx, stamps=stamps, voxel=self.mapview.voxel, now=time.monotonic())
            return name
        except Exception:  # noqa: BLE001
            self.failed += 1
            return None

    def plan(self, why, pose, goals, route, error, plan_ms, replans) -> None:
        try:
            x, y, yaw = pose
            gx, gy = goals[-1]
            row = {"why": why, "pose": [round(x, 3), round(y, 3)], "yaw_deg": _deg(yaw), "goals": [[round(a, 3), round(b, 3)] for a, b in goals],
                   "goal_distance_m": round(math.hypot(gx - x, gy - y), 3), "goal_bearing_deg": _deg(math.atan2(gy - y, gx - x) - yaw),
                   "plan_ms": round(plan_ms), "replans": replans, "ok": error is None}
            if route is None:
                row["error"] = error
            else:
                row.update(route=[[round(a, 3), round(b, 3)] for a, b in route], partial=bool(getattr(route, "partial", False)),
                           route_end_to_goal_m=round(math.dist(route[-1], goals[-1]), 3))
            if why == "new goal":
                row["map"] = self.snapshot_map()
            self.event("plan", row)
        except Exception:  # noqa: BLE001
            self.failed += 1

    def track(self, now: float, nav, state, controller, cmd) -> None:
        if now < self._next_track:
            return
        try:
            path = getattr(nav, "goal_path", None)
            if path is None and math.hypot(cmd[0], cmd[1]) < 0.05:
                return
            self._next_track = now + TRACK_PERIOD_S
            row = {"cmd": [round(float(v), 3) for v in cmd], "goal_active": path is not None}
            fix = getattr(nav, "fix", None)
            if fix is not None:
                _t, x, y, yaw = fix
                row.update(pose=[round(x, 3), round(y, 3)], localiser_yaw_deg=_deg(yaw), off_route_m=cross_track(path, x, y))
            if state is not None:
                w, qx, qy, qz = state.imu.quat
                imu = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
                row["imu_yaw_deg"] = _deg(imu)
                yaw0, cyaw = getattr(controller, "_yaw0", None), getattr(controller, "yaw", None)
                row["walk_correction_deg"] = round(math.degrees(getattr(controller, "walk_correction", 0.0)), 1)
                if cyaw is not None:
                    row["commanded_yaw_deg"] = _deg(cyaw)
                    if yaw0 is not None:                     # + = the body points left of what was asked
                        row["body_minus_commanded_deg"] = _deg(imu - yaw0 - cyaw)
            follower = getattr(getattr(nav, "s", None), "follower", None)
            row["follower"] = getattr(follower, "state", None)
            row["partial"] = bool(getattr(nav, "partial", False))
            self.event("track", row)
        except Exception:  # noqa: BLE001
            self.failed += 1
