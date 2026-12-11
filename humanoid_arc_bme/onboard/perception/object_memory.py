"""Object memory: what the camera has seen, kept in the MAP frame so an object stays known after the robot turns away from it.

Stdlib + numpy only. One entry per object: (label, colour) and a position in the map frame, built from detections that fall
within `merge_radius_m` of each other. Rules, all on perception FRAMES (a frame is one new scene stamp, never one control tick):

* confirmation k-of-n: an entry counts only after it was detected in at least `k` of its last `n` frames. A frame counts for an
  entry only when the entry was EXPECTED in view (inside the camera cone and the reliable range); a frame that looked elsewhere
  (the robot turned away) changes nothing;
* a miss is an expected-in-view frame without a detection. `n` misses in a row remove the entry (the object is gone or was moved);
* staleness: an entry not seen for `stale_s` is no longer returned and is purged (people move objects while the robot is not looking).

Frames: the scene is the stack's list of objects in the body frame (x forward, y left); `pose` is (x, y, yaw) in the map frame.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from collections.abc import Sequence

from humanoid_arc_bme.onboard.perception.scene import SceneObject
from humanoid_arc_bme.onboard.validation import is_num


@dataclass(frozen=True)
class MemoryConfig:
    k: int = 3                          # detected in at least k of the last n expected-in-view frames = confirmed
    n: int = 5
    merge_radius_m: float = 0.15        # detections of one (label, colour) closer than this are the same object (depth noise ~ 2-5 cm)
    stale_s: float = 120.0              # an object unseen this long may have been moved: not trusted, purged
    view_half_angle_rad: float = 0.5    # an entry is "expected in view" within this of the camera axis (the head camera sees +-0.6 rad)
    view_min_m: float = 0.5             # ... and between these ranges (the detector is reliable there; the sim camera sees the table edge at 1 m)
    view_max_m: float = 2.0

    def __post_init__(self):
        if not (isinstance(self.k, int) and isinstance(self.n, int) and 1 <= self.k <= self.n):
            raise ValueError("MemoryConfig: 1 <= k <= n (integers)")
        for name in ("merge_radius_m", "stale_s", "view_half_angle_rad", "view_min_m", "view_max_m"):
            if not is_num(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"MemoryConfig.{name}: must be a finite number > 0")
        if self.view_min_m >= self.view_max_m or self.view_half_angle_rad >= math.pi:
            raise ValueError("MemoryConfig: view_min_m < view_max_m and view_half_angle_rad < pi")


@dataclass
class MemoryEntry:
    label: str
    color: str
    xyz: tuple[float, float, float]     # map frame; the near surface the camera saw (the mean of the detections)
    first: float                        # stamp of the first and the last detection
    last: float
    hits: int = 0                       # detections / expected-in-view frames without one, over the entry's life
    misses: int = 0
    window: deque = field(default_factory=deque, repr=False)   # the last n expected-in-view frames: True = detected


class ObjectMemory:
    def __init__(self, cfg: MemoryConfig | None = None):
        self.cfg = cfg or MemoryConfig()
        self.entries: list[MemoryEntry] = []
        self._stamp = -math.inf

    def clear(self) -> None:
        self.entries, self._stamp = [], -math.inf

    # ------------------------------------------------------------------ geometry
    @staticmethod
    def _to_map(pose, p):
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        return (x + c * p[0] - s * p[1], y + s * p[0] + c * p[1], p[2])

    def _in_view(self, pose, xyz) -> bool:
        dx, dy = xyz[0] - pose[0], xyz[1] - pose[1]
        rng = math.hypot(dx, dy)
        bearing = math.remainder(math.atan2(dy, dx) - pose[2], 2.0 * math.pi)
        c = self.cfg
        return c.view_min_m <= rng <= c.view_max_m and abs(bearing) <= c.view_half_angle_rad

    # ------------------------------------------------------------------ update
    def observe(self, stamp: float, pose, scene: Sequence[SceneObject]) -> bool:
        """Fold one perception frame (scene stamp `stamp`, robot `pose`) into the memory. A stamp that is not newer than the last
        frame is the same frame again (the stack serves one scene for several control ticks) and is ignored: returns False."""
        if not stamp > self._stamp:
            return False
        self._stamp = stamp
        self.entries = [e for e in self.entries if stamp - e.last <= self.cfg.stale_s]
        c = self.cfg
        matched: set[int] = set()
        for obj in scene:
            p = self._to_map(pose, obj.position_body)
            best, bd = None, c.merge_radius_m
            for e in self.entries:
                d = math.dist(e.xyz[:2], p[:2])
                if id(e) not in matched and e.label == obj.label and e.color == obj.color and d <= bd:
                    best, bd = e, d
            if best is None:
                best = MemoryEntry(obj.label, obj.color, p, stamp, stamp, window=deque(maxlen=c.n))
                self.entries.append(best)
            else:
                w = 1.0 / min(best.hits + 1, c.n)          # running mean over the last n detections: noise averages out, a moved object follows
                best.xyz = tuple(a + (b - a) * w for a, b in zip(best.xyz, p))
            best.hits += 1
            best.last = stamp
            best.window.append(True)
            matched.add(id(best))
        for e in self.entries:
            if id(e) not in matched and self._in_view(pose, e.xyz):
                e.misses += 1
                e.window.append(False)
        self.entries = [e for e in self.entries if not (len(e.window) == c.n and not any(e.window))]
        return True

    # ------------------------------------------------------------------ query
    def confirmed(self, now: float) -> list[MemoryEntry]:
        """Entries detected in at least k of their last n expected-in-view frames and not stale at `now`."""
        return [e for e in self.entries if sum(e.window) >= self.cfg.k and now - e.last <= self.cfg.stale_s]

    def as_scene(self, now: float, pose) -> list[SceneObject]:
        """The confirmed entries as objects in the body frame of `pose`, nearest first: what the command resolver and the pick path
        read, the same shape as a camera scene (so a remembered object and a visible one are resolved by the same code)."""
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        out = []
        for e in self.confirmed(now):
            dx, dy = e.xyz[0] - x, e.xyz[1] - y
            body = (c * dx + s * dy, -s * dx + c * dy, e.xyz[2])
            out.append(SceneObject(e.label, e.color, sum(e.window) / len(e.window), body, 0, None, math.hypot(body[0], body[1])))
        return sorted(out, key=lambda o: o.range_m)

    def forget(self, label: str, color: str, near_xy, radius_m: float) -> None:
        """Remove the entries of (label, colour) within `radius_m` of `near_xy` (map): the object was taken."""
        self.entries = [e for e in self.entries
                        if not (e.label == label and e.color == color and math.dist(e.xyz[:2], tuple(near_xy[:2])) <= radius_m)]
