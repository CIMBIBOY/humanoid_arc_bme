"""SIM ONLY: a Livox Mid-360-like lidar for Isaac Sim 5.1, which has no usable RTX Mid-360 (Isaac Sim 6 has; isaac/sensors.py uses it there).

The rays are PhysX scene queries (`omni.physx` scene-query interface) from the lidar frame of the robot, so the scan costs CPU time in the
sensor process only, no render. The pattern, the self filter and the frame conversion are pure numpy (tested without Isaac); only `cast`
touches PhysX. The Mid-360 pattern is non-repetitive: every frame samples a different set of directions in 360 deg x (-7..+52 deg),
here a golden-ratio low-discrepancy sequence shifted by the frame number (no rosette, an approximation like isaac/lidar_profiles).
The robot's own body is excluded as the real driver's self filter does: a ray that hits a collider under the robot prim continues behind it.
The points then go through the same body-frame conversion and the same `LidarFrame` as the RTX path (SensorRig), so every consumer is shared.
"""

from __future__ import annotations

import time

import numpy as np

GOLDEN = 0.6180339887498949
PHI2 = 0.7548776662466927          # the 2-D plastic-number sequence: no lattice lines in (azimuth, elevation)


def mid360_pattern(n: int, frame: int, vfov_deg=(-7.0, 52.0)) -> tuple[np.ndarray, np.ndarray]:
    """(azimuth deg in [0, 360), elevation deg in vfov) of `n` rays of frame number `frame`: low-discrepancy and different every frame.
    Elevation is uniform in sin(el) over the field of view (equal solid angle), azimuth uniform."""
    i = np.arange(n, dtype=np.float64) + float(frame) * n
    u, v = (0.5 + GOLDEN * i) % 1.0, (0.5 + PHI2 * i) % 1.0
    lo, hi = np.sin(np.radians(vfov_deg[0])), np.sin(np.radians(vfov_deg[1]))
    return u * 360.0, np.degrees(np.arcsin(lo + v * (hi - lo)))


def directions(az_deg, el_deg) -> np.ndarray:
    """Unit directions in the sensor frame (x forward, z up) of the given angles, (N, 3)."""
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=-1)


def is_own(path: str, robot_path: str) -> bool:
    """Is a hit collider a part of the robot (its prim or a child of it)? Those hits are the robot's own body: skipped."""
    return bool(path) and (path == robot_path or path.startswith(robot_path + "/"))


def sensor_to_body(pts, R_mount: np.ndarray, link_R: np.ndarray, link_p) -> np.ndarray:
    """Points in the (possibly rolled) sensor frame -> the body frame of the stack: undo the mount roll (R_mount), then the link frame's
    extrinsic (rotation matrix `link_R`, position `link_p`). One function for the RTX and the raycast path."""
    return (np.asarray(pts) @ np.asarray(R_mount).T) @ np.asarray(link_R).T + np.asarray(link_p)


class RaycastLidar:
    """`n_rays` rays per frame, cast until `budget_s` is used (the rest of the pattern is dropped: fewer points, never a stalled frame)."""

    MAX_SKIPS = 3                                                   # own-body hits passed per ray

    def __init__(self, robot_path: str, n_rays: int, min_range: float, max_range: float, budget_s: float, vfov_deg=(-7.0, 52.0)):
        import omni.physx

        self.q = omni.physx.get_physx_scene_query_interface()
        self.robot_path, self.n, self.rmin, self.rmax, self.budget, self.vfov = robot_path, int(n_rays), float(min_range), float(max_range), float(budget_s), vfov_deg
        self.frame = 0
        self.stats = {"frames": 0, "cast_s": [], "cast_n": [], "own_skips": 0, "hits": []}

    def scan(self, origin, R_link: np.ndarray, R_mount: np.ndarray):
        """One frame from the sensor at world `origin` with the link frame's rotation `R_link` and the mount roll `R_mount`.
        Returns (az_deg, el_deg, dist) of the rays that hit something within range (sensor frame angles)."""
        az, el = mid360_pattern(self.n, self.frame, self.vfov)
        self.frame += 1
        d_world = (directions(az, el) @ np.asarray(R_mount).T) @ np.asarray(R_link).T       # sensor frame -> link frame -> world
        o = np.asarray(origin, float)
        out = np.full(self.n, np.nan)
        t0 = time.perf_counter()
        done = 0
        for k in range(self.n):
            if k % 64 == 0 and time.perf_counter() - t0 > self.budget:
                break
            d, along = d_world[k], self.rmin
            for _ in range(self.MAX_SKIPS + 1):
                h = self.q.raycast_closest(tuple(o + d * along), tuple(d), self.rmax - along)
                if not h or not h.get("hit"):
                    break
                along += float(h["distance"])
                if is_own(str(h.get("collision", "")), self.robot_path):
                    self.stats["own_skips"] += 1
                    along += 0.005
                    continue
                out[k] = along
                break
            done += 1
        dt = time.perf_counter() - t0
        ok = np.isfinite(out)
        self.stats["frames"] += 1
        self.stats["cast_s"].append(dt)
        self.stats["cast_n"].append(done)
        self.stats["hits"].append(int(ok.sum()))
        return az[ok], el[ok], out[ok]

    def summary(self) -> str:
        s = self.stats
        if not s["frames"]:
            return "raycast lidar: no frames"
        c = np.array(s["cast_s"]) * 1e3
        return (f"raycast lidar: {s['frames']} frames, {np.mean(s['cast_n']):.0f} rays cast and {np.mean(s['hits']):.0f} returns per frame, "
                f"{c.mean():.1f} ms mean / {np.percentile(c, 95):.1f} ms p95 / {c.max():.1f} ms max per frame, {s['own_skips']} own-body hits passed")
