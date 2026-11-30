"""Lidar mount geometry and a self-calibration check from one standing scan. numpy only.

The real Mid-360 on our G1 is mounted INVERTED (user report 2026-11-26); sensor_mounts.yaml models that as roll 180 (robot entry). The
exact tilt, the roll sign and the height are UNMEASURED. `check_mount` takes one scan in the lidar's own frame while the robot stands
still on a flat floor, converts it with the configured extrinsic, fits the floor plane and reports how far the plane's normal is from
vertical (a roll / pitch residual) and how far the plane is from z = 0 (height residual). `MountGate` (used by LivoxSource) withholds
every scan until a check passed: a lidar whose extrinsic disagrees with the floor by more than the tolerance is not used at all.

Residual signs: pitch_down_err_deg > 0 means the sensor really points further DOWN than configured (add it to pitch_down_deg);
roll_err_deg > 0 means the sensor is really rolled further about +x (body forward) than configured. With roll 180 configured and an
UPRIGHT unit (or the reverse), the floor appears ~2 x mount height ABOVE the sensor: no floor is found below and the check fails with
"no floor below the lidar" and reports whether the opposite roll would fit (`flip_fits`).
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import numpy as np

from humanoid_arc_bme.onboard.pipeline.interfaces import Pose


def floor_start_m(lidar_to_body: Pose, vfov_deg=(-7.0, 52.0), azimuth_deg: float = 0.0, n: int = 241) -> float:
    """Nearest horizontal distance (from the body origin, along `azimuth_deg`, 0 = forward) at which a ray of the lidar meets the floor
    (z = 0 of the ground-referenced body frame). inf: no ray of that azimuth reaches the floor. Rays: all elevations of vfov_deg in the
    lidar's own frame, all lidar azimuths; the body azimuth is matched within 3 deg."""
    R = lidar_to_body.rotation_matrix()
    t = np.asarray(lidar_to_body.position, float)
    el = np.radians(np.linspace(vfov_deg[0], vfov_deg[1], n))
    az = np.radians(np.arange(0.0, 360.0, 1.0))
    E, A = np.meshgrid(el, az)
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3) @ R.T
    down = d[:, 2] < -1e-6
    s = -t[2] / d[down, 2]
    hit = t[None, :] + d[down] * s[:, None]
    ang = np.degrees(np.arctan2(hit[:, 1], hit[:, 0]))
    sel = np.abs((ang - azimuth_deg + 180.0) % 360.0 - 180.0) <= 3.0
    if not sel.any():
        return math.inf
    return float(np.min(np.hypot(hit[sel, 0], hit[sel, 1])))


@dataclass(frozen=True)
class MountCheck:
    ok: bool
    why: str
    roll_err_deg: float = math.nan
    pitch_down_err_deg: float = math.nan
    height_err_m: float = math.nan
    n_floor: int = 0
    flip_fits: bool = False             # the same scan fits the floor with the roll changed by 180 deg (inverted <-> upright mix-up)


def _fit_plane(p: np.ndarray, rng, iters: int = 200, tol: float = 0.03):
    """RANSAC + least squares plane through (N, 3) points. Returns (unit normal with nz >= 0, d with n.p + d = 0, inlier mask) or None."""
    if len(p) < 30:
        return None
    best = None
    for _ in range(iters):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        nrm = np.cross(b - a, c - a)
        ln = float(np.linalg.norm(nrm))
        if ln < 1e-9:
            continue
        nrm /= ln
        inl = np.abs((p - a) @ nrm) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 30:
        return None
    q = p[best]
    c = q.mean(axis=0)
    _, _, vt = np.linalg.svd(q - c, full_matrices=False)
    nrm = vt[-1]
    if nrm[2] < 0:
        nrm = -nrm
    return nrm, -float(nrm @ c), np.abs(p @ nrm - float(nrm @ c)) < tol


def _floor_candidates(points_body: np.ndarray, sensor_z: float, r_lo: float, r_hi: float) -> np.ndarray:
    r = np.hypot(points_body[:, 0], points_body[:, 1])
    return points_body[(r >= r_lo) & (r <= r_hi) & (points_body[:, 2] < sensor_z - 0.4) & (np.abs(points_body[:, 2]) < 0.5)]


def check_mount(points_lidar, lidar_to_body: Pose, tol_deg: float = 3.0, tol_height_m: float = 0.08, r_range_m=(0.6, 4.0),
                min_floor_points: int = 200, min_floor_fraction: float = 0.5, seed: int = 0) -> MountCheck:
    """One standing scan (lidar frame, flat floor around the robot, nothing else required) against the configured extrinsic.
    ok = a floor plane is found below the sensor with |roll_err|, |pitch_down_err| <= tol_deg and |height_err| <= tol_height_m."""
    p = np.asarray(points_lidar, float).reshape(-1, 3)
    p = p[np.isfinite(p).all(axis=1)]
    R = lidar_to_body.rotation_matrix()
    t = np.asarray(lidar_to_body.position, float)
    rng = np.random.default_rng(seed)

    def body(Rm):
        return p @ Rm.T + t

    def fit(Rm):
        cand = _floor_candidates(body(Rm), t[2], *r_range_m)
        if len(cand) < min_floor_points:
            return None, len(cand)
        f = _fit_plane(cand, rng)
        if f is None or f[2].sum() < max(min_floor_points, min_floor_fraction * len(cand)):
            return None, len(cand)
        return f, int(f[2].sum())

    flip = R @ np.diag([1.0, -1.0, -1.0])                         # the same mount with the roll changed by 180 deg
    f, n_floor = fit(R)
    f_alt, _ = fit(flip)
    flip_fits = f_alt is not None and float(f_alt[0][2]) > math.cos(math.radians(tol_deg))
    if f is None:
        return MountCheck(False, f"no floor below the lidar with the configured extrinsic ({n_floor} candidate points)"
                          + ("; the scan fits a floor with the roll changed by 180 deg: inverted/upright mix-up?" if flip_fits else ""),
                          n_floor=n_floor, flip_fits=flip_fits)
    nrm, d, _ = f
    roll_err = math.degrees(math.atan2(nrm[1], nrm[2]))
    pitch_err = -math.degrees(math.atan2(nrm[0], nrm[2]))
    height_err = -d / nrm[2]                                       # plane height under the body origin (expected 0)
    bad = []
    if abs(roll_err) > tol_deg:
        bad.append(f"roll off by {roll_err:+.1f} deg")
    if abs(pitch_err) > tol_deg:
        bad.append(f"pitch off by {pitch_err:+.1f} deg")
    if abs(height_err) > tol_height_m:
        bad.append(f"floor {height_err:+.2f} m from z = 0 (mount height / pelvis height)")
    return MountCheck(not bad, "; ".join(bad) if bad else "floor agrees with the configured extrinsic", roll_err, pitch_err, height_err,
                      n_floor, flip_fits)


class MountGate:
    """Withholds lidar scans until `check_mount` passed on `passes_needed` consecutive scans. After a pass the gate stays open (a
    start-up check: stand the robot still on a flat floor when the stack starts). Results are kept in `last` for the run log."""

    def __init__(self, lidar_to_body: Pose, tol_deg: float = 3.0, tol_height_m: float = 0.08, passes_needed: int = 3):
        self.pose, self.tol_deg, self.tol_h, self.need = lidar_to_body, tol_deg, tol_height_m, int(passes_needed)
        self.passed, self.streak, self.last, self.n_checked = False, 0, None, 0
        self._lock = threading.Lock()

    def offer(self, points_lidar) -> bool:
        """Feed one raw scan; True once the gate is open."""
        with self._lock:
            if self.passed:
                return True
            r = check_mount(points_lidar, self.pose, self.tol_deg, self.tol_h, seed=self.n_checked)
            self.n_checked += 1
            self.last = r
            self.streak = self.streak + 1 if r.ok else 0
            self.passed = self.streak >= self.need
            return self.passed
