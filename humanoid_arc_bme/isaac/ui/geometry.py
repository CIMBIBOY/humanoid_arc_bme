"""The scene and the robot as triangle meshes for the page's 3D view: read once from the live USD stage, sent once to the browser.

Every visible mesh (and cube, the scene structure is made of cubes) is grouped by the body that carries it: the nearest ancestor with a
rigid-body API (a robot link, a door panel, a loose object), or none (walls, floors, door frames: static, in world coordinates). A
body's triangles are in that body's frame, so the page only needs the bodies' poses (`View3D.poses()` in view3d.py) to animate them.

The G1 visuals have about 550k triangles (the hands alone 325k). They are reduced by vertex clustering on a grid (`cell` metres per
body kind): a few millimetres keep the silhouette and cut the payload to a few MB. Pure pxr + numpy: works with usd-core outside Kit.
"""

from __future__ import annotations

import json
import struct

import numpy as np

ROBOT_CELL = 0.004          # metres: vertex clustering grid for the robot (visual detail the page needs, not physics)
SCENE_CELL = 0.002          # scene meshes are small already (authored boxes); clustering only merges duplicates


def _triangles(mesh) -> tuple[np.ndarray, np.ndarray] | None:
    """(points (N, 3), triangles (M, 3)) of a UsdGeom.Mesh, polygons fanned into triangles."""
    pts = mesh.GetPointsAttr().Get()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    idx = mesh.GetFaceVertexIndicesAttr().Get()
    if not pts or not counts or not idx:
        return None
    pts, counts, idx = np.asarray(pts, np.float64), np.asarray(counts, np.int64), np.asarray(idx, np.int64)
    if counts.sum() != len(idx):
        return None
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    tris = []
    for k in range(3, int(counts.max(initial=0)) + 1):                 # one vectorised pass per polygon size
        s = starts[counts == k]
        if len(s) == 0:
            continue
        for j in range(1, k - 1):
            tris.append(np.stack([idx[s], idx[s + j], idx[s + j + 1]], axis=1))
    if not tris:
        return None
    return pts, np.concatenate(tris)


def _cube(size: float) -> tuple[np.ndarray, np.ndarray]:
    h = size / 2.0
    p = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)], np.float64)
    t = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return p, t


def _box(lo, hi) -> tuple[np.ndarray, np.ndarray]:
    p, t = _cube(1.0)
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    return (p + 0.5) * (hi - lo) + lo, t


def cluster(points: np.ndarray, tris: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Vertex clustering: every vertex snaps to the mean of its grid cell; triangles that collapse are dropped."""
    if cell <= 0 or len(points) == 0:
        return points, tris
    keys = np.floor(points / cell).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    n = int(inv.max()) + 1
    acc = np.zeros((n, 3))
    np.add.at(acc, inv, points)
    cnt = np.bincount(inv, minlength=n)[:, None]
    new_pts = acc / cnt
    t = inv[tris]
    keep = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
    t = t[keep]
    first = np.unique(np.sort(t, axis=1), axis=0, return_index=True)[1]       # drop duplicates, keep the original winding
    return new_pts, t[np.sort(first)]


def _matrix(m) -> np.ndarray:
    return np.array([[m[i][j] for j in range(4)] for i in range(4)], np.float64)        # USD: row vectors, p' = p @ M


def _class_of(prim, robot_root: str | None) -> str:
    if robot_root and str(prim.GetPath()).startswith(robot_root):
        return "robot"
    p = prim
    while p and p.GetPath().pathString != "/":
        a = p.GetAttribute("arc:semantic:class")
        if a and a.HasAuthoredValue():
            return str(a.Get())
        p = p.GetParent()
    return "other"


def extract(stage, roots: list[str], robot_root: str | None = None, dynamic=None, time=None) -> list[dict]:
    """Visible meshes under `roots`, grouped by (body, class). Each part: body (prim path or None = world), cls, points (N, 3) float32
    in the body frame, triangles (M, 3) uint32. `dynamic(body path)`: whether that body moves and gets its own frame on the page;
    without it every rigid body does. The others are baked into world coordinates (a door frame, a fixed base)."""
    from pxr import Usd, UsdGeom, UsdPhysics

    time = Usd.TimeCode.Default() if time is None else time
    cache = UsdGeom.XformCache(time)
    groups: dict = {}
    for root in roots:
        top = stage.GetPrimAtPath(root)
        if not top:
            continue
        for prim in Usd.PrimRange(top, Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Gprim):
                continue
            img = UsdGeom.Imageable(prim)
            if img.ComputeVisibility(time) == UsdGeom.Tokens.invisible or img.ComputePurpose() in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
                continue
            if prim.IsA(UsdGeom.Mesh):
                got = _triangles(UsdGeom.Mesh(prim))
            elif prim.IsA(UsdGeom.Cube):
                got = _cube(float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0))
            else:                                                        # other gprims: their extent box is enough for a view
                ext = UsdGeom.Boundable(prim).GetExtentAttr().Get()
                got = _box(ext[0], ext[1]) if ext else None
            if got is None:
                continue
            body = prim
            while body and body.GetPath().pathString != "/" and not body.HasAPI(UsdPhysics.RigidBodyAPI):
                body = body.GetParent()
            body = body if body and body.GetPath().pathString != "/" else None
            if body is not None and dynamic is not None and not dynamic(str(body.GetPath())):
                body = None
            m = _matrix(cache.GetLocalToWorldTransform(prim))
            if body is not None:
                m = m @ np.linalg.inv(_matrix(cache.GetLocalToWorldTransform(body)))
            pts = np.c_[got[0], np.ones(len(got[0]))] @ m
            key = (None if body is None else str(body.GetPath()), _class_of(prim, robot_root))
            g = groups.setdefault(key, ([], [], [0]))
            g[0].append(pts[:, :3])
            g[1].append(got[1] + g[2][0])
            g[2][0] += len(pts)
    parts = []
    for (body, cls), (pl, tl, _) in groups.items():
        pts, tris = cluster(np.concatenate(pl), np.concatenate(tl), ROBOT_CELL if cls == "robot" else SCENE_CELL)
        if len(tris):
            parts.append({"body": body, "cls": cls, "points": pts.astype(np.float32), "triangles": tris.astype(np.uint32)})
    return parts


def pack(parts: list[dict], bodies: list[str]) -> bytes:
    """One binary for the page: uint32 header length, the JSON header (padded to 4 bytes), then per part its float32 points and its
    uint32 triangle indices, in header order. A part's `body` is its index in `bodies` (the order poses are sent in), -1 = world."""
    head, blobs, off = [], [], 0
    for p in parts:
        pb, tb = p["points"].tobytes(), p["triangles"].tobytes()
        head.append({"body": -1 if p["body"] is None else bodies.index(p["body"]), "cls": p["cls"], "points": [off, len(p["points"])], "triangles": [off + len(pb), len(p["triangles"])]})
        blobs += [pb, tb]
        off += len(pb) + len(tb)
    h = json.dumps({"parts": head, "bodies": bodies}).encode()
    h += b" " * (-len(h) % 4)
    return struct.pack("<I", len(h)) + h + b"".join(blobs)
