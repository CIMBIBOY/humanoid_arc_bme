"""The robot's own body as ONE model for every obstacle guard: what a depth camera or lidar mounted on the G1 sees of the G1 itself. numpy + json.

Why (sim 2026-11-27: 7 of 10 click-to-go trials stopped on the robot's own hands; robot run 104449: "blocked" at 0.40-0.46 m in every direction):
several overlapping self filters existed (a blind radius, a body-axis cylinder, a fixed hand box, side bands, an arm skeleton with a guessed
radius), each tuned to one pose and each able to hide a real obstacle. This is the one replacement:

* GEOMETRY from the robot's own link meshes: `robots/g1/own_body_capsules.json` holds capsules (segment + radius, in the link frame) that CONTAIN every
  vertex of the G1 USD link meshes and the Dex3 palm and finger meshes (scripts/export_own_body_geometry.py). No radius is a guess.
* POSE from the MEASURED joints (waist, legs, arms, and the Dex3 finger joints when given) by forward kinematics of the URDF, in the same ground
  referenced body frame the guards use (pelvis frame + pelvis height; the pelvis LINK, as in Unitree's USD). A link whose joints are not all
  measured is left out of the mask (the guard then sees it: safe); finger joints that are not measured widen the finger capsules by
  UNMEASURED_FINGER_M instead of guessing a finger pose.
* MOTION: a sensor frame is older than the joint state paired with it, so a fast hand sits where it WAS. Every capsule grows by
  speed x latency_s (its speed from two successive joint states, capped by max_dilation_m); with an unknown speed (first state, a gap) it does not
  grow: hiding too little makes the guard stop (safe), hiding too much hides an obstacle.
* MARGIN: margin_m on top of everything, for the forward kinematics and the camera extrinsics that are not yet measured against each other
  (robot gate R2: the hand in the depth image against forward kinematics; sensor_mounts.yaml `own_body:` holds the value).
* HELD OBJECT: while the robot carries something it is part of the body. `set_held_object` / `clear_held_object` (called by the task layer) put a
  vertical cylinder or an axis-aligned box at the tool point of the holding hand(s); it follows the hand and grows with the hand's speed.

A point is "own body" when it is inside a (grown) capsule or the held object. `BodyShapes.mask` is the single test every guard uses.
"""

from __future__ import annotations

import json
import math
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..g1_layout import LEFT_ARM_JOINTS, LEFT_LEG_JOINTS, RIGHT_ARM_JOINTS, RIGHT_LEG_JOINTS, WAIST_JOINTS
from ..manipulation.kinematics import DEFAULT_TOOL_OFFSET, DEFAULT_URDF, _axis_rotation
from ..paths import BME_ROOT, CONFIG_DIR

GEOMETRY = BME_ROOT / "humanoid_arc_bme" / "robots" / "g1" / "own_body_capsules.json"
MOUNTS = CONFIG_DIR / "sensor_mounts.yaml"
LINK_PREFIX = "g1_29dof_with_hand_rev_1_0_"
BODY_JOINTS = WAIST_JOINTS + LEFT_LEG_JOINTS + RIGHT_LEG_JOINTS + LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS    # a complete body model needs all of them
UNMEASURED_FINGER_M = 0.08      # finger capsules grow by this when the Dex3 joints are not given (a finger moves < ~0.1 m between open and closed)
MIN_DT_S = 1e-3                 # two joint states closer than this in time give no speed: the previous one is used
HELD_SHAPES = ("cylinder", "box")


@dataclass(frozen=True)
class OwnBodyConfig:
    margin_m: float = 0.04          # m added to every shape: forward kinematics vs the (unmeasured) camera/lidar extrinsics. UNMEASURED: robot gate R2
    latency_s: float = 0.10         # s from the instant a frame is captured to the joint state it is paired with. UNMEASURED (D435 depth ~0.05-0.1 s)
    max_dilation_m: float = 0.20    # m: the most speed x latency may grow a shape (a hand at 2 m/s); a larger sweep is not hidden
    max_dt_s: float = 0.5           # s: two joint states further apart than this give no speed

    @classmethod
    def load(cls, path=MOUNTS) -> "OwnBodyConfig":
        """The `own_body:` block of config/sensor_mounts.yaml (every key optional); the defaults when the file or the block is absent."""
        import yaml

        try:
            raw = (yaml.safe_load(Path(path).read_text()) or {}).get("own_body") or {}
        except FileNotFoundError:
            raw = {}
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"sensor_mounts.yaml own_body: unknown key(s) {sorted(unknown)}")
        return cls(**{k: float(v) for k, v in raw.items()})


@dataclass(frozen=True)
class HeldObject:
    shape: str                          # "cylinder" (vertical axis) | "box" (axes along the body frame)
    size: tuple                         # cylinder: (radius, height); box: (length x, width y, height z), metres
    hand: str = "right"                 # which tool point carries it: "left" | "right" | "both" (the middle of the two)
    offset: tuple = (0.0, 0.0, 0.0)     # object centre from that tool point, body frame (x forward, y left, z up), metres


def _held(shape, size, hand, offset) -> HeldObject:
    if shape not in HELD_SHAPES:
        raise ValueError(f"held object shape: one of {HELD_SHAPES}, got {shape!r}")
    size = tuple(float(v) for v in size)
    if len(size) != (2 if shape == "cylinder" else 3) or not all(math.isfinite(v) and v > 0.0 for v in size):
        raise ValueError(f"held {shape}: size {'(radius, height)' if shape == 'cylinder' else '(x, y, z)'} of positive lengths, got {size!r}")
    if hand not in ("left", "right", "both"):
        raise ValueError(f"held object hand: left | right | both, got {hand!r}")
    offset = tuple(float(v) for v in offset)
    if len(offset) != 3 or not all(math.isfinite(v) for v in offset):
        raise ValueError(f"held object offset: three finite numbers, got {offset!r}")
    return HeldObject(shape, size, hand, offset)


@dataclass(frozen=True)
class BodyShapes:
    """The own body at one instant, grown for motion and margin: capsules (a[i] -> b[i], radius r[i]) and an optional held object
    (kind, centre, half sizes: cylinder (radius, half height), box (hx, hy, hz)). All in the frame of the points that are tested."""

    a: np.ndarray                       # (n, 3)
    b: np.ndarray                       # (n, 3)
    r: np.ndarray                       # (n,)
    held: tuple | None = None

    def apply(self, fn) -> "BodyShapes":
        """The same shapes with `fn` ((M, 3) points -> (M, 3) points, a rigid transform: the gravity levelling of the guards) applied."""
        held = None if self.held is None else (self.held[0], fn(self.held[1][None])[0], self.held[2])
        return BodyShapes(fn(self.a), fn(self.b), self.r, held)

    def mask(self, points) -> np.ndarray:
        """(N,) bool, True = the point is the robot itself. Non-finite points are not (the callers drop them)."""
        p = np.asarray(points, float).reshape(-1, 3)
        out = np.zeros(len(p), dtype=bool)
        if len(p) == 0:
            return out
        lo, hi = np.minimum(self.a, self.b) - self.r[:, None], np.maximum(self.a, self.b) + self.r[:, None]
        cand = np.flatnonzero(np.all((p >= lo.min(axis=0)) & (p <= hi.max(axis=0)), axis=1))      # one box round the whole body first
        pc, hit = p[cand], np.zeros(len(cand), dtype=bool)
        by_x = np.argsort(pc[:, 0])                                              # each capsule then looks only at the points in its x range
        xs = pc[by_x, 0]
        for k in range(len(self.r)):
            i0, i1 = np.searchsorted(xs, (lo[k, 0], hi[k, 0]))
            sel = by_x[i0:i1]
            sel = sel[~hit[sel] & np.all((pc[sel, 1:] >= lo[k, 1:]) & (pc[sel, 1:] <= hi[k, 1:]), axis=1)]
            if sel.size == 0:
                continue
            q, ab = pc[sel], self.b[k] - self.a[k]
            t = np.clip(((q - self.a[k]) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
            hit[sel[((q - (self.a[k] + t[:, None] * ab)) ** 2).sum(axis=1) <= self.r[k] ** 2]] = True
        out[cand] = hit
        if self.held is not None:
            kind, c, half = self.held
            d = np.abs(p - c)
            with np.errstate(invalid="ignore"):
                inside = (np.hypot(d[:, 0], d[:, 1]) <= half[0]) & (d[:, 2] <= half[1]) if kind == "cylinder" else np.all(d <= half, axis=1)
            out |= inside
        return out


@lru_cache(maxsize=1)
def _tree() -> tuple:
    """The URDF links parent first: ((link, parent index or -1, joint name, kind, origin xyz, origin rotation, axis), ...); link names without the prefix."""
    rows, children = {}, {}
    for j in ET.parse(DEFAULT_URDF).getroot().findall("joint"):
        o, a = j.find("origin"), j.find("axis")
        xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
        r, p, y = (float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split())
        cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
        rot = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                        [-sp, cp * sr, cp * cr]])
        axis = np.array([float(v) for v in (a.get("xyz") if a is not None else "1 0 0").split()])
        child, parent = j.find("child").get("link"), j.find("parent").get("link")
        rows[child] = (parent, j.get("name"), j.get("type"), xyz, rot, axis / np.linalg.norm(axis))
        children.setdefault(parent, []).append(child)
    order, todo = [], [LINK_PREFIX + "pelvis"]
    while todo:
        link = todo.pop(0)
        order.append(link)
        todo += children.get(link, [])
    index = {link: i for i, link in enumerate(order)}
    short = lambda link: link[len(LINK_PREFIX):] if link.startswith(LINK_PREFIX) else link        # the waist and torso links carry no prefix
    out = [(short(order[0]), -1, "", "fixed", np.zeros(3), np.eye(3), np.zeros(3))]
    for link in order[1:]:
        parent, name, kind, xyz, rot, axis = rows[link]
        out.append((short(link), index[parent], name, kind, xyz, rot, axis))
    return tuple(out)


def link_poses(joints: dict) -> dict:
    """{link name (no prefix): (rotation, position)} of every URDF link in the pelvis frame for the joint angles in `joints` (a joint
    that is missing counts as 0)."""
    poses = []
    for _link, parent, name, kind, xyz, rot, axis in _tree():
        if parent < 0:
            poses.append((np.eye(3), np.zeros(3)))
            continue
        pr, pt = poses[parent]
        r = pr @ rot
        if kind != "fixed":
            r = r @ _axis_rotation(axis, float(joints.get(name, 0.0)))
        poses.append((r, pt + pr @ xyz))
    return {t[0]: p for t, p in zip(_tree(), poses)}


class OwnBody:
    """The geometry (capsules per link) and the held object. One instance serves all guards of a process (`shared()`): the task layer sets the
    held object once, every guard masks it. Each guard keeps its own `BodyTracker` (the speeds come from ITS successive states)."""

    def __init__(self, cfg: OwnBodyConfig | None = None, geometry=GEOMETRY):
        self.cfg = OwnBodyConfig.load() if cfg is None else cfg
        rows = json.loads(Path(geometry).read_text())["capsules"]
        links = sorted({r["link"] for r in rows})
        self._links = links
        self._link_of = np.array([links.index(r["link"]) for r in rows])
        self._a = np.array([r["a"] for r in rows], float)
        self._b = np.array([r["b"] for r in rows], float)
        self._r = np.array([r["r"] for r in rows], float)
        joint_of = {t[0]: t[2] for t in _tree() if "_hand_" in t[0]}               # the Dex3 finger links and their joints (the palm rides on the wrist yaw link)
        self._finger_joint = [joint_of.get(r["link"], "") for r in rows]           # "" = not a finger capsule
        self._held: HeldObject | None = None
        self._lock = threading.Lock()

    # ----- the held object
    def set_held_object(self, shape: str, size, hand: str = "right", offset=(0.0, 0.0, 0.0)) -> None:
        """The robot now carries an object: a "cylinder" (radius, height; vertical axis, e.g. a mug) or a "box" (x, y, z lengths along the body
        axes) centred `offset` (body frame) from the tool point of `hand` ("left" | "right" | "both"). Replaces any earlier one."""
        held = _held(shape, size, hand, offset)
        with self._lock:
            self._held = held

    def clear_held_object(self) -> None:
        with self._lock:
            self._held = None

    @property
    def held_object(self) -> HeldObject | None:
        return self._held

    # ----- the pose
    def capsules(self, joints, pelvis_height_m: float):
        """(a, b, r, valid, tools) for the measured `joints` ({name: rad}) in the ground-referenced body frame: every capsule (a -> b, radius r) and
        `valid`, which capsules could be placed. A link is placed only if every joint on its chain to the pelvis was measured and is finite (the
        Dex3 finger joints excepted: absent ones widen the finger capsules by UNMEASURED_FINGER_M); the others are not masked, which is the safe
        direction (the pelvis needs none). `tools` = {"left": point, "right": point} of the hands whose wrist could be placed."""
        q = {n: float(v) for n, v in (joints or {}).items() if math.isfinite(float(v))}
        tree = _tree()
        ok = np.zeros(len(tree), dtype=bool)
        for i, (_link, parent, name, kind, *_rest) in enumerate(tree):
            ok[i] = (parent < 0 or ok[parent]) and (kind == "fixed" or name in q or "_hand_" in name)
        index = {t[0]: i for i, t in enumerate(tree)}
        valid = ok[[index[l] for l in self._links]][self._link_of]
        poses = link_poses(q)
        rot = np.stack([poses[l][0] for l in self._links])[self._link_of]
        pos = np.stack([poses[l][1] for l in self._links])[self._link_of]
        up = np.array([0.0, 0.0, float(pelvis_height_m)])
        a = np.einsum("nij,nj->ni", rot, self._a) + pos + up
        b = np.einsum("nij,nj->ni", rot, self._b) + pos + up
        r = self._r + UNMEASURED_FINGER_M * np.array([j != "" and j not in q for j in self._finger_joint])
        tools = {s: poses[f"{s}_wrist_yaw_link"][1] + poses[f"{s}_wrist_yaw_link"][0] @ np.asarray(DEFAULT_TOOL_OFFSET) + up
                 for s in ("left", "right") if ok[index[f"{s}_wrist_yaw_link"]]}
        return a, b, r, valid, tools

    def tracker(self) -> "BodyTracker":
        return BodyTracker(self)


@lru_cache(maxsize=1)
def shared() -> OwnBody:
    """The process-wide body: the task layer calls set_held_object on it, the guards that were not given another one mask with it."""
    return OwnBody()


class BodyTracker:
    """One guard's view of the body over time: from each joint state to `BodyShapes`, grown by speed x latency from the previous state."""

    def __init__(self, body: OwnBody):
        self.body = body
        self._prev: tuple | None = None            # (stamp, a, b, valid, tools, speed per capsule, speed per tool point)

    def reset(self) -> None:
        self._prev = None

    def update(self, joints, pelvis_height_m: float, stamp: float) -> BodyShapes:
        """The body for the joint state `joints` taken at `stamp` (seconds, any clock). Capsules whose joints are not all measured are left out
        (not masked: the guard sees them, never the reverse)."""
        a, b, r, valid, tools = self.body.capsules(joints, pelvis_height_m)
        c = self.body.cfg
        prev = self._prev
        if prev is not None and 0.0 <= stamp - prev[0] < MIN_DT_S:
            speed, tool_speed = prev[5], prev[6]                 # the same instant twice: the speed of the last pair
        else:
            speed, tool_speed = np.zeros(len(r)), {s: 0.0 for s in tools}      # unknown speed: no growth (see the module docstring)
            if prev is not None and MIN_DT_S <= stamp - prev[0] <= c.max_dt_s:
                dt, both = stamp - prev[0], valid & prev[3]
                speed[both] = (np.maximum(np.linalg.norm(a - prev[1], axis=1), np.linalg.norm(b - prev[2], axis=1)) / dt)[both]
                tool_speed = {s: (float(np.linalg.norm(tools[s] - prev[4][s]) / dt) if s in prev[4] else 0.0) for s in tools}
            self._prev = (stamp, a, b, valid, tools, speed, tool_speed)
        grow = np.minimum(speed * c.latency_s, c.max_dilation_m)
        held = self.body.held_object
        return BodyShapes(a[valid], b[valid], (r + grow + c.margin_m)[valid],
                          None if held is None else self._held_shape(held, tools, tool_speed, c))

    @staticmethod
    def _held_shape(h: HeldObject, tools: dict, tool_speed: dict, c: OwnBodyConfig) -> tuple | None:
        hands = ("left", "right") if h.hand == "both" else (h.hand,)
        if any(s not in tools for s in hands):
            return None                                          # the carrying hand cannot be placed: not masked
        centre = np.mean([tools[s] for s in hands], axis=0) + np.asarray(h.offset)
        g = c.margin_m + min(max(tool_speed.get(s, 0.0) for s in hands) * c.latency_s, c.max_dilation_m)
        s = np.asarray(h.size)
        return ("cylinder", centre, np.array([s[0] + g, s[1] / 2 + g])) if h.shape == "cylinder" else ("box", centre, s / 2 + g)
