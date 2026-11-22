"""The 3D view's mesh export (isaac/ui/geometry.py): grouping by body, frames, clustering and the binary layout the page parses.
Needs pxr (usd-core or Isaac's); skipped without it. In-memory stages only."""

import json
import struct

import numpy as np
import pytest

pytest.importorskip("pxr")

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402

from humanoid_arc_bme.isaac.ui import geometry as G  # noqa: E402


def _stage():
    st = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(st, "/World")
    wall = UsdGeom.Cube.Define(st, "/World/Scene/wall")
    wall.GetSizeAttr().Set(1.0)
    wall.AddTranslateOp().Set(Gf.Vec3d(2.0, 0.0, 1.0))
    wall.GetPrim().CreateAttribute("arc:semantic:class", Sdf.ValueTypeNames.Token).Set("wall")
    body = UsdGeom.Xform.Define(st, "/World/Robot/link")
    body.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.5))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    part = UsdGeom.Cube.Define(st, "/World/Robot/link/visual")
    part.GetSizeAttr().Set(0.2)
    part.AddTranslateOp().Set(Gf.Vec3d(0.1, 0.0, 0.0))
    hidden = UsdGeom.Cube.Define(st, "/World/Robot/link/hidden")
    UsdGeom.Imageable(hidden.GetPrim()).MakeInvisible()
    return st


def test_static_parts_are_in_world_and_bodies_in_their_own_frame():
    parts = G.extract(_stage(), ["/World/Scene", "/World/Robot"], robot_root="/World/Robot")
    by = {(p["body"], p["cls"]): p for p in parts}
    wall = by[(None, "wall")]["points"]
    assert np.allclose(wall.min(0), [1.5, -0.5, 0.5]) and np.allclose(wall.max(0), [2.5, 0.5, 1.5])
    link = by[("/World/Robot/link", "robot")]
    assert np.allclose(link["points"].min(0), [0.0, -0.1, -0.1], atol=1e-6)        # the link's 0.5 m height is NOT in the points
    assert len(link["triangles"]) == 12                                              # the invisible cube is left out


def test_a_body_that_is_not_dynamic_is_baked_into_world():
    parts = G.extract(_stage(), ["/World/Robot"], robot_root="/World/Robot", dynamic=lambda path: False)
    assert [p["body"] for p in parts] == [None]
    assert np.isclose(parts[0]["points"][:, 2].min(), 0.4)


def test_clustering_merges_close_vertices_and_drops_collapsed_triangles():
    pts = np.array([[0, 0, 0], [0.001, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    tris = np.array([[0, 1, 2], [0, 2, 3], [1, 2, 3]])
    p, t = G.cluster(pts, tris, 0.01)
    assert len(p) == 3 and len(t) == 1                         # [0,1,2] collapses, [0,2,3] and [1,2,3] become the same triangle


def test_pack_layout_matches_what_the_page_reads():
    parts = G.extract(_stage(), ["/World/Scene", "/World/Robot"], robot_root="/World/Robot")
    bodies = ["/World/Robot/link"]
    b = G.pack(parts, bodies)
    hl = struct.unpack("<I", b[:4])[0]
    assert hl % 4 == 0
    head = json.loads(b[4:4 + hl])
    assert head["bodies"] == bodies
    base = 4 + hl
    for h, p in zip(head["parts"], parts):
        assert h["body"] == (-1 if p["body"] is None else 0)
        got = np.frombuffer(b, np.float32, h["points"][1] * 3, base + h["points"][0]).reshape(-1, 3)
        tri = np.frombuffer(b, np.uint32, h["triangles"][1] * 3, base + h["triangles"][0]).reshape(-1, 3)
        assert np.array_equal(got, p["points"]) and np.array_equal(tri, p["triangles"])
