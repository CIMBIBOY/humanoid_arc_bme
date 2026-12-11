"""Offline: fit the robot's own-body capsules from the link meshes of Unitree's G1 USD (+ the Dex3 hand USD) and write
humanoid_arc_bme/robots/g1/own_body_capsules.json, which onboard/sensors/own_body.py loads (numpy + json only on the robot).

Needs `pxr` (pip usd-core), e.g. ~/.venvs/sati_twin/bin/python. Run from the repo root:
  python scripts/export_own_body_geometry.py --g1 <assets>/G1_29dof/configuration --out humanoid_arc_bme/robots/g1/own_body_capsules.json

Method (per mesh, i.e. per link visual, in the LINK frame): the first principal axis u of the vertices is the capsule axis. The mesh is cut
into slabs of at most SLAB_M along u; each slab becomes one capsule whose axis runs through the centre of the slab's cross-section box and
whose radius is the largest distance of any slab vertex to the capsule axis segment. A capsule is convex, so a capsule that contains every
vertex contains the whole mesh: the model never under-covers the geometry (it over-covers flat or bent parts by at most the slab shape).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom

SLAB_M = 0.08          # longest capsule along its axis; shorter slabs follow a bent or tapered link more closely
HAND_USD = {"left": "three_finger_hand/three_finger_hand_base_left.usd", "right": "three_finger_hand/three_finger_hand_base_right.usd"}
BODY_USD = "g1_29dof_with_hand_rev_1_0_physics.usd"
SKIP = {"pelvis_contour_link", "logo_link"}        # a second visual of the pelvis (covered by pelvis) and a badge
PALM = "_hand_palm_link"


def mesh_points(stage, mesh_prim, link_prim) -> np.ndarray:
    """Vertices of a mesh expressed in the frame of its link prim, (n, 3)."""
    cache = UsdGeom.XformCache(0)
    rel = cache.GetLocalToWorldTransform(mesh_prim) * cache.GetLocalToWorldTransform(link_prim).GetInverse()
    p = np.asarray(UsdGeom.Mesh(mesh_prim).GetPointsAttr().Get(), float)
    m = np.array(rel).reshape(4, 4)             # USD row-vector convention: p' = p M
    return (np.c_[p, np.ones(len(p))] @ m)[:, :3]


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def fit_capsules(v: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, float]]:
    c = v.mean(axis=0)
    u = np.linalg.svd(v - c, full_matrices=False)[2][0]
    e1 = np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    t = (v - c) @ u
    n = max(1, math.ceil((t.max() - t.min()) / SLAB_M))
    edges = np.linspace(t.min(), t.max(), n + 1)
    out = []
    for i in range(n):
        sel = (t >= edges[i]) & (t <= edges[i + 1])
        if not sel.any():
            continue
        s = v[sel]
        # the capsule's end caps reach r beyond its end points: pull the end points in so the caps fill the slab ends
        ctr = c + e1 * (((s - c) @ e1).min() + ((s - c) @ e1).max()) / 2 + e2 * (((s - c) @ e2).min() + ((s - c) @ e2).max()) / 2
        lo, hi = ((s - ctr) @ u).min(), ((s - ctr) @ u).max()
        a, b = ctr + u * lo, ctr + u * hi
        r = float(_seg_dist(s, a, b).max())
        mid = (lo + hi) / 2
        shrink = min(r, (hi - lo) / 2)
        a, b = ctr + u * (mid - ((hi - lo) / 2 - shrink)), ctr + u * (mid + ((hi - lo) / 2 - shrink))
        r = float(max(_seg_dist(s, a, b).max(), 1e-3))
        out.append((a, b, r))
    return out


def collect(stage, prefix_from_link) -> list[dict]:
    rows = []
    for link in stage.GetPrimAtPath("/visuals").GetChildren():
        for mesh in Usd.PrimRange(link):
            if not mesh.IsA(UsdGeom.Mesh) or link.GetName() in SKIP:
                continue
            name = prefix_from_link(link, mesh)
            for a, b, r in fit_capsules(mesh_points(stage, mesh, link)):
                rows.append({"link": name, "a": np.round(a, 4).tolist(), "b": np.round(b, 4).tolist(), "r": round(r, 4)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g1", required=True, help="assets/G1_29dof/configuration")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = Path(args.g1)
    rows = collect(Usd.Stage.Open(str(cfg / BODY_USD)), lambda link, mesh: link.GetName())
    # the Dex3 palm is rigid with the wrist yaw link (a prim of its own in the left file, a child of the wrist yaw prim in the right file);
    # the fingers are links of their own
    for side, f in HAND_USD.items():
        rows += collect(Usd.Stage.Open(str(cfg / f)), lambda link, mesh, side=side: link.GetName().replace(PALM, "_wrist_yaw_link"))
    json.dump({"source": "G1 USD link meshes + Dex3 hand USD, fitted by scripts/export_own_body_geometry.py", "slab_m": SLAB_M,
               "frame": "URDF link frame (link names without the g1_29dof_with_hand_rev_1_0_ prefix)", "capsules": rows},
              open(args.out, "w"), indent=0)
    print(len(rows), "capsules")


if __name__ == "__main__":
    main()
