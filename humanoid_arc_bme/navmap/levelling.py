"""Pose rotation helpers and per-frame floor-plane levelling. numpy only.

`to_rotation` accepts a 3x3 matrix, a 4x4 transform or a quaternion (x, y, z, w). `fit_floor_plane` finds the dominant near-horizontal plane of ONE
frame (RANSAC on 3-point normals gated to the tilt cone around `up`, then SVD refit), robust to walls and boxes; `level_rotation` is the
minimal rotation (no yaw) that takes the fitted normal to +z. Gates: too few points / too small a plane / tilt over `max_tilt_deg` -> `ok=False`.
"""
from __future__ import annotations
import math
import numpy as np


def quat_to_rot(q) -> np.ndarray:
    """Rotation matrix (body -> world) of q = (x, y, z, w): scalar LAST (ROS geometry_msgs / DLIO odometry order). NOT the
    (w, x, y, z) order of onboard/geometry.py and the get-up engine (standup/scripted/balance.py). Normalised; zero raises."""
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-9:
        raise ValueError("zero quaternion")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rpy_to_rot(roll, pitch, yaw) -> np.ndarray:
    """R = Rz(yaw) Ry(pitch) Rx(roll), radians (the usual ROS convention)."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def to_rotation(rot) -> np.ndarray:
    """3x3 matrix | 4x4 transform | quaternion (x, y, z, w) | None (identity) -> 3x3 rotation (orthonormalised, det +1 checked)."""
    if rot is None:
        return np.eye(3)
    a = np.asarray(rot, dtype=np.float64)
    if a.shape == (4,):
        return quat_to_rot(a)
    if a.shape == (4, 4):
        a = a[:3, :3]
    if a.shape != (3, 3) or not np.isfinite(a).all():
        raise ValueError("rotation must be 3x3, 4x4 or a quaternion (x, y, z, w)")
    u, _, vt = np.linalg.svd(a)
    r = u @ vt
    if np.linalg.det(r) < 0:
        raise ValueError("rotation matrix is a reflection")
    return r


def rot_between(a, b) -> np.ndarray:
    """Minimal rotation taking unit vector a to unit vector b."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -1 + 1e-9:                                   # antiparallel: half turn about any axis normal to a
        ax = np.cross(a, [1.0, 0, 0])
        if np.linalg.norm(ax) < 1e-6:
            ax = np.cross(a, [0, 1.0, 0])
        ax /= np.linalg.norm(ax)
        return 2 * np.outer(ax, ax) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def level_rotation(normal_up) -> np.ndarray:
    """Rotation R_l with R_l @ normal_up = +z (minimal, leaves the yaw alone). Apply as p_level = p @ R_l.T."""
    return rot_between(normal_up, [0.0, 0.0, 1.0])


def tilt_deg(R) -> float:
    """Angle between the body/sensor z axis of rotation R and the world z axis."""
    return math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2])))))


def fit_floor_plane(points, up=(0.0, 0.0, 1.0), max_tilt_deg: float = 20.0, inlier_tol: float = 0.03, min_points: int = 300,
                    min_inliers: int = 200, iters: int = 300, max_pts: int = 3000, seed: int = 0, search_cone_deg: float = 45.0,
                    lower_plane_frac: float = 0.5, lower_plane_gap_m: float = 0.15) -> dict:
    """Dominant near-horizontal plane of `points` (N,3), normal oriented towards `up` (a prior, in the same frame as the points; for a sensor frame
    that is not levelled at all it may be off by up to `search_cone_deg`). Plane: n . p = d.
    Floor choice: the most supported plane; if a clearly LOWER (along `up`) plane has >= lower_plane_frac of its support, that one (floor under a table top).
    Returns dict ok, reason ('' | too_few_points | no_plane | plane_too_small | tilt_exceeds), normal (3,), d, tilt_deg (vs `up`), n_inliers, frac, rms.
    ok is False if the gates fail; normal/d are still filled when a plane was found (so callers can log it)."""
    up = np.asarray(up, float) / np.linalg.norm(up)
    out = {"ok": False, "reason": "", "normal": None, "d": float("nan"), "tilt_deg": float("nan"), "n_inliers": 0, "frac": 0.0, "rms": float("nan")}
    P = np.asarray(points, float).reshape(-1, 3)
    P = P[np.isfinite(P).all(axis=1)]
    if len(P) < min_points:
        out["reason"] = "too_few_points"
        return out
    rng = np.random.default_rng(seed)
    if len(P) > max_pts:
        P = P[rng.choice(len(P), max_pts, replace=False)]
    idx = rng.integers(0, len(P), size=(iters, 3))
    a, b, c = P[idx[:, 0]], P[idx[:, 1]], P[idx[:, 2]]
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1)
    n = n / np.maximum(ln, 1e-12)[:, None]
    n = n * np.where(n @ up < 0, -1.0, 1.0)[:, None]
    ok = (ln > 1e-6) & (n @ up >= math.cos(math.radians(search_cone_deg)))
    if not ok.any():
        out["reason"] = "no_plane"
        return out
    n, a = n[ok], a[ok]
    d = np.einsum("ij,ij->i", n, a)
    cnt = (np.abs(P @ n.T - d[None, :]) < inlier_tol).sum(0)
    best = int(np.argmax(cnt))
    pick = best
    low = np.flatnonzero((cnt >= lower_plane_frac * cnt[best]) & (d < d[best] - lower_plane_gap_m))
    if len(low):
        pick = int(low[np.argmax(cnt[low])])
    nn, dd = n[pick], float(d[pick])
    for _ in range(4):                                  # refit on the inliers (SVD), then re-collect
        m = np.abs(P @ nn - dd) < inlier_tol
        if m.sum() < 3:
            break
        Q = P[m]
        cen = Q.mean(0)
        nn = np.linalg.svd(Q - cen, full_matrices=False)[2][-1]
        nn = nn if nn @ up >= 0 else -nn
        dd = float(nn @ cen)
    res = P @ nn - dd
    m = np.abs(res) < inlier_tol
    ni = int(m.sum())
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(nn @ up)))))
    out.update(normal=nn, d=dd, tilt_deg=tilt, n_inliers=ni, frac=ni / len(P), rms=float(np.sqrt(np.mean(res[m] ** 2))) if ni else float("nan"))
    if ni < min_inliers:
        out["reason"] = "plane_too_small"
    elif tilt > max_tilt_deg:
        out["reason"] = "tilt_exceeds"
    else:
        out["ok"] = True
    return out
