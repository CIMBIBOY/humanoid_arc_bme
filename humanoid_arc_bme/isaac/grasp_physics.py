"""Physics settings of the OLD IsaacLab pick demo (scripts/pick_place/run_pick_place.py), measured live 2026-11-26 (scratch_pickref/run_pick_place_dump.py,
gates/old_env_dump.json), next to what our scene uses. STATUS: applying these to our fixed-base harness did NOT restore a box lift
(scripts/isaac/hand_grasp_factors.py); the old demo itself lifts with every one of the differing values below set back to ours
(object mu 0.5, table mu 0.2, object contactOffset 0.1, hand effort 1.4, hand kp 60), so none of them is the cause.

Use `apply_object_material` for scratch objects so pick runs at least start from the old demo's contact setup.
"""

from __future__ import annotations

OLD = {
    "object_friction": (1.5, 1.5), "table_friction": (1.0, 1.0), "ground_friction": (1.0, 1.0), "restitution": 0.0,
    "hand_actuator": {"stiffness": 20.0, "damping": 2.0, "effort_limit": 300.0, "velocity_limit": 100.0},       # IsaacLab 'hands' group; USD maxForce 1.4 N m is overridden
    "physics": {"gpu_dynamics": True, "solver": "TGS", "ccd": False, "bounce_threshold": 0.5, "friction_offset_threshold": 0.04, "friction_correlation_distance": 0.025, "dt": 1 / 200},
    "articulation_solver_iterations": (8, 4),
    "object_collider_offsets": "none authored (PhysX defaults; Isaac-API DynamicCuboid authors contactOffset 0.1, torsional patch 1.0)",
    "grasp": {"wrist": "pelvis yaw only (z up)", "pocket_in_wrist": (0.12, 0.045, 0.0), "final_hand_q": {"index_0": 0.69, "middle_0": 0.70, "index_1": 0.9, "middle_1": 0.9,
              "thumb_0": -0.02, "thumb_1": 0.03, "thumb_2": -0.68}, "object_in_wrist_at_lift": (0.1086, 0.0498, 0.0033)},
}


def apply_object_material(prim, static: float = 1.5, dynamic: float = 1.5) -> None:
    """Bind a physics material with the old demo's object friction and clear the Isaac-API collider offsets (call before world.reset())."""
    from isaacsim.core.api.materials import PhysicsMaterial
    from pxr import UsdShade

    mat = PhysicsMaterial(f"{prim.GetPath()}_mat", static_friction=static, dynamic_friction=dynamic, restitution=0.0)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(mat.prim), UsdShade.Tokens.strongerThanDescendants, "physics")
    for an in ("physxCollision:contactOffset", "physxCollision:restOffset", "physxCollision:torsionalPatchRadius", "physxCollision:minTorsionalPatchRadius"):
        if prim.HasAttribute(an):
            prim.GetAttribute(an).Clear()
