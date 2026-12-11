"""The waist correction of head-sensor points. numpy + the URDF only. (The robot's own body as a sensor sees it is sensors/own_body.py.)

Why (user report 2026-11-26: the real Mid-360 is mounted INVERTED, vertical FOV about -52..+7 deg in the body instead of -7..+52):
* The lidar is rigid with torso_link, which turns with the three waist joints; LivoxSource converts with the extrinsic for the waist at
  zero. The door skill leans the waist up to 0.2 rad: an inverted lidar sees the floor from ~0.9 m, and 0.17 rad of uncorrected waist
  pitch lifts the floor 2 m ahead by ~0.34 m into the obstacle band. `waist_correct` re-expresses the points with the measured waist.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np


def _torso(q3) -> tuple:
    from ..skills.door_frames import torso_in_pelvis

    return torso_in_pelvis(tuple(float(v) for v in q3))


@lru_cache(maxsize=1)
def _torso0() -> tuple:
    return _torso((0.0, 0.0, 0.0))


def waist_correct(points_body: np.ndarray, waist_q, pelvis_height_m: float, tol_rad: float = 1e-3) -> np.ndarray:
    """Head-sensor points converted with the waist-at-zero extrinsic -> the same points with the measured waist (yaw, roll, pitch):
    p' = T_torso(q) T_torso(0)^-1 p, about the pelvis (ground-referenced z shifted by the pelvis height). Unchanged below tol_rad."""
    p = np.asarray(points_body, float).reshape(-1, 3)
    q = np.asarray(waist_q, float)
    if p.size == 0 or float(np.max(np.abs(q))) < tol_rad:
        return p
    R0, t0 = _torso0()
    Rq, tq = _torso(q)
    R = Rq @ R0.T
    t = tq - R @ t0
    h = np.array([0.0, 0.0, float(pelvis_height_m)])
    return (p - h) @ R.T + t + h
