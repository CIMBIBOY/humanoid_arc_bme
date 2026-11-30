"""Frame conversion (T_gmap_odom) and Route chunking for the existing /api/route command."""
from __future__ import annotations
import math
import numpy as np
from .config import NavMapConfig


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class MapOdomTransform:
    """gmap = R(yaw) * odom + (x, y). Immutable: replace the object, never mutate it."""
    __slots__ = ("x", "y", "yaw")

    def __init__(self, x=0.0, y=0.0, yaw=0.0):
        object.__setattr__(self, "x", float(x)); object.__setattr__(self, "y", float(y)); object.__setattr__(self, "yaw", wrap(float(yaw)))

    def __setattr__(self, k, v):
        raise AttributeError("MapOdomTransform is immutable")

    @classmethod
    def identity(cls):
        return cls(0.0, 0.0, 0.0)

    @classmethod
    def from_poses(cls, pose_gmap, pose_odom):
        """The T with T(pose_odom) == pose_gmap (both (x, y, yaw))."""
        yaw = wrap(pose_gmap[2] - pose_odom[2])
        c, s = math.cos(yaw), math.sin(yaw)
        return cls(pose_gmap[0] - (c * pose_odom[0] - s * pose_odom[1]), pose_gmap[1] - (s * pose_odom[0] + c * pose_odom[1]), yaw)

    def odom_to_gmap(self, xy):
        a = np.asarray(xy, float)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        R = np.array([[c, -s], [s, c]])
        out = a @ R.T + (self.x, self.y)
        return out if a.ndim > 1 else (float(out[0]), float(out[1]))

    def gmap_to_odom(self, xy):
        a = np.asarray(xy, float)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        R = np.array([[c, -s], [s, c]])
        out = (a - (self.x, self.y)) @ R           # R^T applied on the right
        return out if a.ndim > 1 else (float(out[0]), float(out[1]))

    def pose_odom_to_gmap(self, pose):
        x, y = self.odom_to_gmap((pose[0], pose[1]))
        return (x, y, wrap(pose[2] + self.yaw))

    def to_dict(self):
        return {"x": self.x, "y": self.y, "yaw": self.yaw}

    def __repr__(self):
        return f"MapOdomTransform(x={self.x:.3f}, y={self.y:.3f}, yaw={math.degrees(self.yaw):.2f}deg)"


def to_chunks(plan, T: MapOdomTransform, start_odom_xy, mode: str = "per_leg", max_len: float | None = None, max_pts: int | None = None):
    """plan.waypoints (gmap) -> list of Route waypoint lists in odom. Converted with the T given (call again with the latest T per chunk).
    per_leg: one waypoint per Route (each leg re-aims from the actual pose: review F1). chain: as many as fit <= max_pts and <= max_len
    from the chunk start; a chunk always ends at the A vertex of a passage so the passage leg starts its own Route."""
    cfg = NavMapConfig()
    max_len = cfg.chunk_max_m if max_len is None else max_len
    max_pts = cfg.chunk_max_pts if max_pts is None else max_pts
    if mode not in ("per_leg", "chain"):
        raise ValueError("mode must be per_leg or chain")
    wp = [T.gmap_to_odom(w) for w in plan.waypoints]
    if mode == "per_leg":
        return [[w] for w in wp]
    break_after = {i for i, l in enumerate(plan.legs) if l.kind == "passage" and i > 0}
    chunks, cur, prev, ln = [], [], tuple(start_odom_xy), 0.0
    for i, w in enumerate(wp):
        d = math.dist(prev, w)
        if cur and (len(cur) >= max_pts or ln + d > max_len):
            chunks.append(cur); cur, ln = [], 0.0
            prev_for = chunks[-1][-1]
            d = math.dist(prev_for, w)
        cur.append(w); ln += d; prev = w
        if (i + 1) in break_after:     # the next leg is the passage leg: it starts a new Route after this vertex
            chunks.append(cur); cur, ln = [], 0.0
    if cur:
        chunks.append(cur)
    return chunks


def route_json(chunk) -> dict:
    return {"waypoints": [[float(x), float(y)] for x, y in chunk], "frame": "map"}
