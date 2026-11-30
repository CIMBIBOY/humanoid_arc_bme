"""Skill-scoped exemptions for the pipeline runner's obstacle guard, used only while a skill task holds an operator-confirmed permit
(api/skill_permit.py). Two, both narrow:

* `zones`: the door leaf at its current estimated angle and the two jamb posts, as map-frame 2-D segments with a half thickness (from the
  door task's geometry, skills/door_task.py). Depth/lidar points inside a zone (plus `margin_m`) and inside the height band are removed
  BEFORE the corridor analysis, the costmap update and the lidar clearance. Every other point - a person, a chair, an unknown object, the
  wall beyond `jamb_post_m` - still stops the robot. Without a usable pose nothing is removed (fail closed).
* `rear`: reverse motion is allowed (instead of the runner's hard stop `reverse_unsensed`) only when a FRESH lidar fed this tick's costmap,
  the costmap is healthy, and its rear corridor (|y| <= rear_half_width, 0.15..rear_range m behind) is clear beyond the stopping distance
  `rear_margin_m + v^2 / (2 a_stop)`. The head lidar does not see LOW obstacles close behind the robot (docs/door_robot_protocol.md):
  the operator's "rear clear for N m" and the runtime's reverse budget cover that; this gate covers what the lidar sees.

numpy only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class SkillExemption:
    task_id: str
    zones: tuple = ()                 # ((x0, y0), (x1, y1), half_thickness) in the MAP frame
    margin_m: float = 0.05
    z_band: tuple = (0.0, 2.3)        # metres above the floor
    rear_allowed: bool = False
    rear_speed_max: float = 0.0
    rear_half_width_m: float = 0.35
    rear_range_m: float = 2.0
    rear_margin_m: float = 0.3
    meta: dict = field(default_factory=dict)


def _dist_to_segments(xy: np.ndarray, zones) -> np.ndarray:
    """Per point: the smallest (distance to a zone's segment minus its half thickness)."""
    out = np.full(len(xy), np.inf)
    for (a, b, h) in zones:
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        L = float(d @ d)
        t = np.zeros(len(xy)) if L < 1e-12 else np.clip(((xy - a) @ d) / L, 0.0, 1.0)
        proj = a + t[:, None] * d
        out = np.minimum(out, np.linalg.norm(xy - proj, axis=1) - float(h))
    return out


def exempt_mask(points_body: np.ndarray, pose_xyyaw, ex: SkillExemption | None) -> np.ndarray:
    """Boolean mask of the gravity-aligned body-frame points (z = height above the floor) to KEEP. All True without an exemption or a pose."""
    p = np.asarray(points_body, float)
    keep = np.ones(len(p), dtype=bool)
    if ex is None or not ex.zones or pose_xyyaw is None or len(p) == 0:
        return keep
    x, y, yaw = pose_xyyaw
    c, s = math.cos(yaw), math.sin(yaw)
    xy = np.stack([x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1]], 1)
    inside = _dist_to_segments(xy, ex.zones) <= ex.margin_m
    band = (p[:, 2] >= ex.z_band[0]) & (p[:, 2] <= ex.z_band[1])
    return ~(inside & band)


def rear_stop_distance(ex: SkillExemption, a_stop: float) -> float:
    return ex.rear_margin_m + ex.rear_speed_max ** 2 / (2.0 * max(a_stop, 1e-6))
