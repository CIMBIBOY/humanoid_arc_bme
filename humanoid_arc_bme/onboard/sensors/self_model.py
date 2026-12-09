"""The robot's own body as the head lidar sees it, and the waist correction of head-sensor points. numpy + the URDF only.

Why (user report 2026-11-26: the real Mid-360 is mounted INVERTED, vertical FOV about -52..+7 deg in the body instead of -7..+52):
* An inverted head lidar looks DOWN onto the robot's own shoulders, forearms and hands (a hand 0.4 m ahead at pelvis height is ~40 deg
  below the lidar: inside the inverted FOV, outside the upright one). The fixed exclusion cylinder (lidar_self_radius_m, 0.25 m) does not
  cover a hand reaching forward, so `arm_points` gives skeleton points of both arms from the measured joints and the runner masks lidar
  returns within a radius of them (RunnerConfig.lidar_arm_radius_m).
* The lidar is rigid with torso_link, which turns with the three waist joints; LivoxSource converts with the extrinsic for the waist at
  zero. The door skill leans the waist up to 0.2 rad: an inverted lidar sees the floor from ~0.9 m, and 0.17 rad of uncorrected waist
  pitch lifts the floor 2 m ahead by ~0.34 m into the obstacle band. `waist_correct` re-expresses the points with the measured waist.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..g1_layout import LEFT_ARM_JOINTS, RIGHT_ARM_JOINTS, WAIST_JOINTS

HAND_EXTRA_M = 0.06          # fingertips beyond the tool point (Dex3, ASSUMED)
STEP_M = 0.04                # spacing of the skeleton points along each segment


@lru_cache(maxsize=4)
def _kin(side: str):
    from ..manipulation.kinematics import G1ArmKinematics

    return G1ArmKinematics(side, use_waist=True, margin_rad=0.0)


def _torso(q3) -> tuple:
    from ..skills.door_frames import torso_in_pelvis

    return torso_in_pelvis(tuple(float(v) for v in q3))


@lru_cache(maxsize=1)
def _torso0() -> tuple:
    return _torso((0.0, 0.0, 0.0))


def arm_points(joints: dict | None, pelvis_height_m: float) -> np.ndarray:
    """(M, 3) points along both arms (shoulder pivots -> elbow -> wrist -> tool -> fingertips) in the ground-referenced body frame
    (pelvis frame + pelvis height). Empty (0, 3) when the joints are missing."""
    if not joints or any(n not in joints for n in WAIST_JOINTS + RIGHT_ARM_JOINTS + LEFT_ARM_JOINTS):
        return np.zeros((0, 3))
    w = [float(joints[n]) for n in WAIST_JOINTS]
    out = []
    for side, names in (("right", RIGHT_ARM_JOINTS), ("left", LEFT_ARM_JOINTS)):
        k = _kin(side)
        q = np.array(w + [float(joints[n]) for n in names])
        rot, tool, _, piv = k._chain(q)
        pts = list(piv[3:]) + [tool, tool + rot[:, 0] * HAND_EXTRA_M]        # arm pivots (not the waist), tool, fingertips
        for a, b in zip(pts[:-1], pts[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / STEP_M)))
            out.extend(a + (b - a) * (i / n) for i in range(n + 1))
    p = np.asarray(out, float)
    p[:, 2] += float(pelvis_height_m)
    return p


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
