"""Door variation for the door benches (needs Kit/pxr; call before world.reset): panel mass, hinge Coulomb friction, hinge damping, handle height.

    from door_vary import sample_variation, apply_door_variation
    var = sample_variation(rng, mass=0.3, friction=0.3, damping=0.3, handle_dz=0.05)   # uniform +-30 % / +-5 cm
    applied = apply_door_variation(stage, "/World/Scene/Objects/obj_001/asset", var)    # returns what was set, read back from USD

This door's hinge (phys.usda) is a velocity drive with target 0, stiffness 0: torque = clip(-damping * qd, +-maxForce). maxForce is the
Coulomb friction (asset 7.78 N m, but scene.usda overrides it to 13.24 N m for obj_001) and damping 5 (USD angular drives: N m s per DEGREE, so the cap
saturates above ~2.6 deg/s: at opening speeds the torque is the Coulomb cap and damping_scale mostly moves that knee - a weak variation; reviewer
finding, units taken from physicalize.py, not measured); mass = the panel's physics:mass (31.9 kg). The handle height moves every
`added_handle_*` mesh and collision box of the panel (both pull and push handles) by `handle_dz` along z; the affordance Xforms too.
"""

from __future__ import annotations


def sample_variation(rng, mass=0.3, friction=0.3, damping=0.3, handle_dz=0.05) -> dict:
    u = lambda a: float(rng.uniform(-a, a)) if a else 0.0            # noqa: E731
    return {"mass_scale": 1.0 + u(mass), "friction_scale": 1.0 + u(friction), "damping_scale": 1.0 + u(damping), "handle_dz": u(handle_dz)}


def apply_door_variation(stage, asset_root: str, var: dict) -> dict:
    from pxr import Gf, Usd, UsdGeom

    root = stage.GetPrimAtPath(asset_root)
    if not root:
        raise RuntimeError(f"no door prim at {asset_root}")
    out = {"handle_prims_moved": []}
    for prim in Usd.PrimRange(root):
        name = prim.GetName()
        if name == "panel" and prim.HasAttribute("physics:mass"):
            a = prim.GetAttribute("physics:mass")
            m0 = float(a.Get())
            a.Set(m0 * var.get("mass_scale", 1.0))
            out["panel_mass_kg"] = [round(m0, 3), round(float(a.Get()), 3)]
        if name == "hinge" and prim.HasAttribute("drive:angular:physics:maxForce"):
            f = prim.GetAttribute("drive:angular:physics:maxForce")
            d = prim.GetAttribute("drive:angular:physics:damping")
            f0, d0 = float(f.Get()), float(d.Get())
            f.Set(f0 * var.get("friction_scale", 1.0))
            d.Set(d0 * var.get("damping_scale", 1.0))
            out["hinge_friction_nm"] = [round(f0, 3), round(float(f.Get()), 3)]
            out["hinge_damping"] = [round(d0, 3), round(float(d.Get()), 3)]
        dz = var.get("handle_dz", 0.0)
        if dz and (name.startswith("added_handle") or (prim.GetParent() and prim.GetParent().GetName() == "Affordances")):
            xf = UsdGeom.Xformable(prim)
            ops = xf.GetOrderedXformOps()
            if ops and ops[0].GetOpType() == UsdGeom.XformOp.TypeTransform:
                m = Gf.Matrix4d(ops[0].Get())
                t = m.ExtractTranslation()
                m.SetTranslateOnly(Gf.Vec3d(t[0], t[1], t[2] + dz))
                ops[0].Set(m)
            elif ops and ops[0].GetOpType() == UsdGeom.XformOp.TypeTranslate:
                t = ops[0].Get()
                ops[0].Set(type(t)(t[0], t[1], t[2] + dz))
            else:
                continue
            out["handle_prims_moved"].append(name)
    # read back where the pull bar's collider now is (world), as a check that the move took
    for prim in Usd.PrimRange(root):
        if prim.GetName() == "added_handle_hinge_bar_box":
            p = UsdGeom.XformCache().GetLocalToWorldTransform(prim).ExtractTranslation()
            out["pull_bar_box_world"] = [round(float(v), 4) for v in p]
        if prim.GetName() == "added_handle_push_hinge_bar_box":
            p = UsdGeom.XformCache().GetLocalToWorldTransform(prim).ExtractTranslation()
            out["push_bar_box_world"] = [round(float(v), 4) for v in p]
    return out
