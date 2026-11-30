"""Door task description (set by the operator per door) and the door's geometry in the map frame.

`DoorTask` holds what the operator measures once at a door with a tape and states in config/door_task.yaml: push or pull, which
side the hinge is on (seen from the robot standing in front of the handle, facing the door), the panel width, how far the bar is from
the latch edge, and the bar's height. Nothing here comes from a simulator or a scene file.

`DoorGeometry.from_handle` combines the task with a handle estimate (perception/handle_detect.py, map frame) into the hinge position, the
opening direction and the angle convention: door angle 0 = closed, positive = open, for both pull (the panel swings toward the robot) and
push (away from it).

`DoorGeometry.clearance` is the doorway clearance model: the robot's torso as a horizontal segment across the shoulders (half length =
max(shoulder, pelvis) half width) with a half depth, against the door panel at a given angle and the wall on both sides of the opening.
The grasping arm is not part of the body model (it touches the handle by design).

numpy only; Python >= 3.10.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np

MODES = ("pull", "push")
HINGE_SIDES = ("left", "right")
HANDLE_KINDS = ("vertical_bar",)


def _pos(name: str, v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
        raise ValueError(f"door task: {name} must be a positive finite number, got {v!r}")
    return float(v)


@dataclass(frozen=True)
class DoorTask:
    """One door, as the operator measured it. Lengths in metres."""

    mode: str                       # "pull": the panel swings toward the robot; "push": away from it
    hinge_side: str                 # "left" | "right", seen from the robot in front of the handle, facing the door
    door_width_m: float             # hinge axis to the latch edge of the panel
    handle_backset_m: float         # latch edge to the bar's axis, along the panel
    handle_height_m: float          # bar centre above the floor
    name: str = "door"
    handle_kind: str = "vertical_bar"
    handle_height_tol_m: float = 0.08   # the detected bar centre must be this close to handle_height_m
    door_thickness_m: float = 0.04
    open_target_deg: float = 80.0   # success: the estimated door angle reaches this
    wall_len_m: float = 0.6         # the clearance model's wall on each side of the opening
    pass_through: bool = False      # push only: walk through the opening after the release
    pass_distance_m: float = 0.6    # how far past the door plane
    handle_source: str = "camera"   # camera | manual | camera_then_manual (manual: `manual_handle`, measured by the operator)
    manual_handle: tuple | None = None   # (forward_m, left_m, height_m): the bar centre relative to the robot at the start (pelvis
                                         # ground point, facing the door squarely); the door normal is taken as the robot's -x

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"door task: mode must be one of {MODES}, got {self.mode!r}")
        if self.hinge_side not in HINGE_SIDES:
            raise ValueError(f"door task: hinge_side must be one of {HINGE_SIDES}, got {self.hinge_side!r}")
        if self.handle_kind not in HANDLE_KINDS:
            raise ValueError(f"door task: handle_kind {self.handle_kind!r} is not supported (only {HANDLE_KINDS}; no lever, no knob)")
        for n in ("door_width_m", "handle_backset_m", "handle_height_m", "handle_height_tol_m", "door_thickness_m", "open_target_deg",
                  "wall_len_m", "pass_distance_m"):
            object.__setattr__(self, n, _pos(n, getattr(self, n)))
        if self.handle_backset_m >= self.door_width_m - 0.2:
            raise ValueError("door task: handle_backset_m must leave at least 0.2 m between the bar and the hinge")
        if not 5.0 <= self.open_target_deg <= 95.0:
            raise ValueError("door task: open_target_deg must be within 5..95")
        if not isinstance(self.pass_through, bool):
            raise ValueError("door task: pass_through must be true or false")
        if self.handle_source not in ("camera", "manual", "camera_then_manual"):
            raise ValueError("door task: handle_source must be camera, manual or camera_then_manual")
        if self.manual_handle is not None:
            mh = tuple(float(v) for v in self.manual_handle)
            if len(mh) != 3 or not (0.2 <= mh[0] <= 1.6 and abs(mh[1]) <= 0.8 and 0.5 <= mh[2] <= 1.5):
                raise ValueError("door task: manual_handle = (forward 0.2..1.6, left -0.8..0.8, height 0.5..1.5) m")
            object.__setattr__(self, "manual_handle", mh)
        if self.handle_source != "camera" and self.manual_handle is None:
            raise ValueError("door task: handle_source manual needs manual_handle")
        if self.pass_through and self.mode != "push":
            raise ValueError("door task: pass_through is implemented for push doors only")

    @property
    def handle_to_hinge_m(self) -> float:
        return self.door_width_m - self.handle_backset_m


def door_task_from_dict(d: dict) -> DoorTask:
    if not isinstance(d, dict):
        raise ValueError("door task: expected a mapping")
    known = {f.name for f in fields(DoorTask)}
    unknown = sorted(set(d) - known)
    if unknown:
        raise ValueError(f"door task: unknown keys {unknown} (a typo would silently use a default)")
    try:
        return DoorTask(**d)
    except TypeError as e:
        raise ValueError(f"door task: {e}") from e


def load_door_task(path) -> DoorTask:
    import yaml  # lazy

    from pathlib import Path

    raw = yaml.safe_load(Path(path).read_text())
    return door_task_from_dict(raw.get("door", raw) if isinstance(raw, dict) else raw)


def rot2(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def rz3(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _seg_seg_dist(a0, a1, b0, b1) -> float:
    """Shortest distance between two 2-D segments."""
    def pt_seg(p, s0, s1):
        d = s1 - s0
        L = float(d @ d)
        t = 0.0 if L < 1e-12 else min(1.0, max(0.0, float((p - s0) @ d) / L))
        return float(np.linalg.norm(p - (s0 + t * d)))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    d1, d2 = cross(b0, b1, a0), cross(b0, b1, a1)
    d3, d4 = cross(a0, a1, b0), cross(a0, a1, b1)
    if d1 * d2 < 0 and d3 * d4 < 0:
        return 0.0
    return min(pt_seg(a0, b0, b1), pt_seg(a1, b0, b1), pt_seg(b0, a0, a1), pt_seg(b1, a0, a1))


@dataclass(frozen=True)
class BodyModel:
    """The torso for the clearance model: a horizontal segment across the body (half length = the wider of pelvis and shoulders) with a
    half depth. UNMEASURED defaults (G1 shoulder width about 0.4 m)."""

    shoulder_half_width_m: float = 0.22
    pelvis_half_width_m: float = 0.15
    half_depth_m: float = 0.12

    @property
    def half_width(self) -> float:
        return max(self.shoulder_half_width_m, self.pelvis_half_width_m)


@dataclass(frozen=True)
class DoorGeometry:
    """Map-frame geometry of one door. 2-D vectors are horizontal (x, y)."""

    task: DoorTask
    hinge: np.ndarray        # (2,) hinge axis
    u: np.ndarray            # (2,) unit, from the hinge toward the latch edge along the closed panel
    n: np.ndarray            # (2,) unit, door normal toward the robot's (approach) side
    sigma: int               # +1/-1: the panel rotates by sigma * angle about +z as it opens
    bar0: np.ndarray         # (3,) bar centre, door closed
    bar_axis: np.ndarray     # (3,) unit
    radius: float            # horizontal hinge-to-bar distance

    @staticmethod
    def from_handle(task: DoorTask, center, axis, plane_normal, standoff_m: float | None = None) -> "DoorGeometry":
        """`center`, `axis`, `plane_normal` (toward the robot) in the map frame, from the handle estimate."""
        c = np.asarray(center, float)
        nv = np.asarray(plane_normal, float)[:2].copy()
        if np.linalg.norm(nv) < 1e-6:
            raise ValueError("door plane normal is vertical: not a door")
        nv /= np.linalg.norm(nv)
        face = -nv
        right = np.array([face[1], -face[0]])          # (face x up) in 2-D: the robot's right when it faces the door
        side = right if task.hinge_side == "right" else -right
        so = 0.0 if standoff_m is None or not math.isfinite(standoff_m) else max(0.0, float(standoff_m))
        plane_pt = c[:2] - nv * so
        hinge = plane_pt + side * task.handle_to_hinge_m
        u = -side
        rel = c[:2] - hinge
        tangent = np.array([-rel[1], rel[0]])          # d/d(angle) of a point rotating about +z
        moves_to_robot = float(tangent @ nv) > 0.0
        sigma = 1 if moves_to_robot == (task.mode == "pull") else -1
        ax = np.asarray(axis, float)
        ax = ax / np.linalg.norm(ax)
        return DoorGeometry(task, hinge, u, nv, sigma, c, ax, float(np.linalg.norm(rel)))

    # --- angles
    def rot(self, angle: float) -> np.ndarray:
        """2x2 rotation of the panel at door angle `angle` (rad)."""
        return rot2(self.sigma * angle)

    def rot3(self, angle: float) -> np.ndarray:
        return rz3(self.sigma * angle)

    def bar_at(self, angle: float) -> np.ndarray:
        xy = self.hinge + self.rot(angle) @ (self.bar0[:2] - self.hinge)
        return np.array([xy[0], xy[1], self.bar0[2]])

    def angle_of(self, point_xy) -> float:
        """Door angle at which the bar's horizontal position would be `point_xy` (signed: opening is positive)."""
        a = self.bar0[:2] - self.hinge
        b = np.asarray(point_xy, float)[:2] - self.hinge
        return self.sigma * math.atan2(a[0] * b[1] - a[1] * b[0], float(a @ b))

    def radial_error(self, point_xy) -> float:
        """How far `point_xy` is from the bar's circle about the hinge (m)."""
        return float(np.linalg.norm(np.asarray(point_xy, float)[:2] - self.hinge)) - self.radius

    def opening_tangent(self, point_xy) -> np.ndarray:
        """Unit direction a point rigidly attached to the panel moves in as the door opens."""
        r = np.asarray(point_xy, float)[:2] - self.hinge
        t = self.sigma * np.array([-r[1], r[0]])
        n = float(np.linalg.norm(t))
        return t / n if n > 1e-9 else t

    # --- clearance model
    def obstacles(self, angle: float) -> list:
        """(segment start, segment end, half thickness) of the panel at `angle` and the wall on both sides of the opening."""
        w, t = self.task.door_width_m, self.task.door_thickness_m
        panel_end = self.hinge + self.rot(angle) @ (self.u * w)
        return [(self.hinge.copy(), panel_end, t / 2.0),
                (self.hinge - self.u * self.task.wall_len_m, self.hinge.copy(), 0.0),
                (self.hinge + self.u * w, self.hinge + self.u * (w + self.task.wall_len_m), 0.0)]

    def clearance(self, pelvis_xy, yaw: float, angle: float, body: BodyModel = BodyModel()) -> float:
        """Smallest gap (m) between the torso model and the panel or the wall; negative = overlap."""
        p = np.asarray(pelvis_xy, float)[:2]
        lat = np.array([-math.sin(yaw), math.cos(yaw)])
        a0, a1 = p - lat * body.half_width, p + lat * body.half_width
        return min(_seg_seg_dist(a0, a1, s0, s1) - body.half_depth_m - h for s0, s1, h in self.obstacles(angle))

    def side_of_plane(self, point_xy) -> float:
        """Signed distance from the closed door plane, positive on the robot's (approach) side."""
        return float((np.asarray(point_xy, float)[:2] - self.hinge) @ self.n)
