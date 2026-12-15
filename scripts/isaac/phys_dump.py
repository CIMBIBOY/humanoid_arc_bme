"""Dump the physics-relevant data of a stage (hand joints, collider/material/offset data, scene) as JSON-able dict. Used on the old IsaacLab pick demo
(scratch_pickref/run_pick_place_dump.py) and on our scene (hand_grasp_factors.py --dump) so the two can be diffed. pxr only; needs an open stage."""
from __future__ import annotations

KEEP = ("physics:", "drive:", "physxJoint:", "physxArticulation:", "physxRigidBody:", "physxCollision:", "physxMaterial:", "physxScene:", "physxSDFMeshCollision:",
        "physxConvexHullCollision:", "physxConvexDecompositionCollision:", "physxLimit:", "state:", "physxPhysicsJointInstancer")


def _attrs(prim, prefixes=KEEP):
    out = {}
    for a in prim.GetAttributes():
        n = a.GetName()
        if n.startswith(prefixes) and a.HasAuthoredValue():
            v = a.Get()
            out[n] = v if isinstance(v, (int, float, str, bool, type(None))) else str(v)
    return out


def dump_stage(stage, robot: str, obj: str | None, table: str | None, extra=()):
    from pxr import Usd, UsdPhysics, UsdShade
    res = {"scene": {}, "hand_joints": {}, "root": {}, "hand_links": {}, "colliders": {}, "materials": {}}
    for p in stage.Traverse():
        if p.GetTypeName() == "PhysicsScene":
            res["scene"][str(p.GetPath())] = _attrs(p, ("physics:", "physxScene:"))
    rp = stage.GetPrimAtPath(robot)
    for p in Usd.PrimRange(rp, Usd.TraverseInstanceProxies()):
        nm = p.GetName()
        if p.HasAPI(UsdPhysics.ArticulationRootAPI) or "physxArticulation:solverPositionIterationCount" in [a.GetName() for a in p.GetAttributes()]:
            res["root"][str(p.GetPath())] = _attrs(p)
        if "hand" in nm and p.IsA(UsdPhysics.Joint):
            res["hand_joints"][nm] = _attrs(p)
        if (p.HasAPI(UsdPhysics.RigidBodyAPI)) and ("right_hand" in nm or nm in ("right_wrist_yaw_link", "pelvis")):
            d = _attrs(p, ("physics:", "physxRigidBody:"))
            d["_instance_proxy"] = p.IsInstanceProxy()
            res["hand_links"][nm] = d
    targets = [(robot, ("right_hand", "right_wrist_yaw_link")), *(( x, ("",)) for x in (obj, table) if x), *((x, ("",)) for x in extra)]
    for root, keys in targets:
        for p in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
            if not p.HasAPI(UsdPhysics.CollisionAPI):
                continue
            path = str(p.GetPath())
            if not any(k in path for k in keys):
                continue
            d = _attrs(p, ("physics:", "physxCollision:", "physxConvexHullCollision:", "physxConvexDecompositionCollision:", "physxSDFMeshCollision:"))
            d["_type"] = p.GetTypeName(); d["_instance_proxy"] = p.IsInstanceProxy()
            b = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")[0]
            d["_material_physics"] = str(b.GetPath()) if b else None
            if not b:
                b2 = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]
                d["_material_default_purpose"] = str(b2.GetPath()) if b2 else None
                b = b2
            if b:
                mp = b.GetPrim()
                res["materials"][str(mp.GetPath())] = _attrs(mp, ("physics:", "physxMaterial:"))
            res["colliders"][path] = d
    return res
