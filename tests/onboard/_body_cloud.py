"""Not a test module. Synthetic sensor returns from the robot's OWN body, for the own-body mask tests: points on the surface of the
model's capsules shrunk to `inside` of their radius (the real link meshes lie inside the capsules, so these are returns a camera or
lidar really gets from the arm, the hand and the legs)."""
from __future__ import annotations

import numpy as np

from humanoid_arc_bme.onboard.g1_layout import LEFT_ARM_JOINTS, MOTOR_JOINTS, RIGHT_ARM_JOINTS
from humanoid_arc_bme.onboard.sensors.own_body import BodyShapes, OwnBody, OwnBodyConfig

PELVIS_H = 0.78
ARMS_DOWN = {n: 0.0 for n in MOTOR_JOINTS}


def pose(**angles) -> dict:
    return dict(ARMS_DOWN, **angles)


# a pick pose: both arms forward, elbows bent, hands low in front (as at a table); the right hand ~0.45 m ahead
PICK = pose(right_shoulder_pitch_joint=-0.9, right_elbow_joint=0.9, left_shoulder_pitch_joint=-0.9, left_elbow_joint=0.9)
# the same with the hands reaching out and down to a table top
TABLE = pose(right_shoulder_pitch_joint=-1.1, right_elbow_joint=0.5, right_wrist_pitch_joint=0.3,
             left_shoulder_pitch_joint=-1.1, left_elbow_joint=0.5, left_wrist_pitch_joint=0.3)


def body(cfg: OwnBodyConfig | None = None) -> OwnBody:
    return OwnBody(cfg or OwnBodyConfig(margin_m=0.04, latency_s=0.1, max_dilation_m=0.2, max_dt_s=0.5))


def shapes(joints, cfg=None, held=None) -> tuple[OwnBody, BodyShapes]:
    """(body, shapes of a body standing still in `joints`), with an optional held object (shape, size, hand, offset)."""
    b = body(cfg)
    if held is not None:
        b.set_held_object(*held)
    t = b.tracker()
    t.update(joints, PELVIS_H, 0.0)
    return b, t.update(joints, PELVIS_H, 0.1)


def surface_points(sh: BodyShapes, n=3000, inside=0.8, seed=0) -> np.ndarray:
    """n points on the capsule surfaces of `sh` (radius x `inside`)."""
    rng = np.random.default_rng(seed)
    k = rng.integers(0, len(sh.r), n)
    t = rng.uniform(0, 1, n)[:, None]
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return sh.a[k] + t * (sh.b[k] - sh.a[k]) + d * (sh.r[k] * inside)[:, None]


def cylinder_surface(centre, radius, height, n=800, seed=1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ang = rng.uniform(0, 2 * np.pi, n)
    return np.c_[centre[0] + radius * np.cos(ang), centre[1] + radius * np.sin(ang), centre[2] + rng.uniform(-height / 2, height / 2, n)]
