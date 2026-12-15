"""Shared Isaac Sim helper: give the G1 the collision geometry the shipped USD lacks.

humanoid_arc/assets/G1_29dof/g1.usd only has colliders on the Dex3 hand links, wrist_yaw, pelvis_contour, torso, head, knees and the feet; the
shoulder, upper arm, elbow/forearm, wrist roll/pitch, hip pitch/roll/yaw, ankle pitch and waist links have none, so in Isaac arms and thighs
pass through the torso, each other and the floor. The G1 MJCF (GR00T-WholeBodyControl ... g1_29dof_with_hand.xml) uses the mesh of every
link as a collision geom (the `contype 0` copy is only visual). This module does the same in USD: the visual mesh of each missing link gets
CollisionAPI + MeshCollisionAPI(convexHull).  Visual meshes are instanceable in g1.usd, so the `visuals` scopes of those links are de-instanced.

Usage (BEFORE world.reset() / the first physics step, right after the robot prim is referenced):
    from standup.scripted.night.isaac_common.colliders import add_extra_colliders      (or sys.path to this directory: `import colliders`)
    info = add_extra_colliders(stage, "/World/Robot")        # returns {"added": [...], "filtered": [...], "skipped": [...]}
Parent-child link pairs never collide inside a PhysX articulation. Extra pairs that overlap at the default pose can be listed in FILTERED_PAIRS.
Self collisions must additionally be on: art.set_enabled_self_collisions(np.array([True])) (Isaac Lab: enabled_self_collisions=True).
"""
from __future__ import annotations

ARM_SIDE = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch")
LEG_SIDE = ("hip_pitch", "hip_roll", "hip_yaw", "ankle_pitch")
WAIST = ("waist_yaw", "waist_roll")
LINKS = [f"{s}_{n}_link" for s in ("left", "right") for n in ARM_SIDE + LEG_SIDE] + [n + "_link" for n in WAIST]
# waist links in the USD carry the rev suffix
LINK_ALIASES = {"waist_yaw_link": ("waist_yaw_link", "waist_yaw_link_rev_1_0"), "waist_roll_link": ("waist_roll_link", "waist_roll_link_rev_1_0")}

# body-name pairs (either order) to exclude from collision although not parent-child: filled from the rest-pose overlap check (see ig_sim --audit)
FILTERED_PAIRS: list[tuple[str, str]] = [
    # overlap of the convex hulls at the default pose (found with ig_sim selftest: free_zero_pose reported these every physics step)
    ("left_ankle_roll_link", "left_knee_link"), ("right_ankle_roll_link", "right_knee_link"), ("torso_link", "waist_yaw_link"),
]


def add_extra_colliders(stage, robot_prim_path: str = "/World/Robot", links=None, filtered_pairs=None, verbose: bool = True, arm_leg_collide: bool = False) -> dict:
    from pxr import Usd, UsdGeom, UsdPhysics

    want = set(links or LINKS)
    for k, al in LINK_ALIASES.items():
        if k in want:
            want |= set(al)
    added, skipped, filtered = [], [], []
    bodies = {}
    for pr in stage.Traverse():
        ps = pr.GetPath().pathString
        if ps.startswith(robot_prim_path) and pr.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies[pr.GetName()] = pr
    # 1. de-instance the visual scopes of the wanted links (instance proxies are read only)
    for nm in sorted(want):
        b = bodies.get(nm)
        if b is None:
            continue
        for d in Usd.PrimRange(b):
            if d.IsInstanceable():
                d.SetInstanceable(False)
    # 2. collision on the visual meshes
    for nm in sorted(want):
        b = bodies.get(nm)
        if b is None:
            continue
        n_here = 0
        for d in Usd.PrimRange(b):
            if d.GetTypeName() == "Mesh" and "/visuals/" in d.GetPath().pathString and not d.IsInstanceProxy():
                UsdPhysics.CollisionAPI.Apply(d)
                UsdPhysics.MeshCollisionAPI.Apply(d).CreateApproximationAttr("convexHull")
                n_here += 1
        (added if n_here else skipped).append(f"{nm}:{n_here}")
    # 2b. self collision has to be on in the USD BEFORE the physics scene is parsed (the runtime tensor API call afterwards does not create the pairs)
    try:
        from pxr import PhysxSchema
        for pr in stage.Traverse():
            if pr.GetPath().pathString.startswith(robot_prim_path) and pr.HasAPI(UsdPhysics.ArticulationRootAPI):
                api = PhysxSchema.PhysxArticulationAPI.Apply(pr)
                a = api.GetEnabledSelfCollisionsAttr()
                prev = a.Get() if a else None
                api.CreateEnabledSelfCollisionsAttr(True).Set(True)
                if verbose:
                    print(f"[colliders] articulation root {pr.GetPath()}: enabledSelfCollisions was {prev}, set True", flush=True)
    except Exception as e:  # noqa: BLE001
        print("[colliders] could not set enabledSelfCollisions:", e, flush=True)
    # 2c. which pairs may collide.  Convex hulls of concave link meshes overlap their neighbours at rest (measured: arm/torso contact for seconds in every run),
    #     and those phantom contacts push the arms and break the get-up.  The rules we need are about the Dex3 HANDS, so: hands (wrist_yaw + Dex3) collide with everything
    #     except their own arm; the extra arm links (shoulder .. wrist pitch) collide with the floor/world only; the extra leg links (hip, ankle pitch) collide with the
    #     hands, the other leg, the floor, but not with trunk or arms; waist links with nothing of the robot.
    if filtered_pairs is None:
        side = lambda n: "left" if n.startswith("left") else "right" if n.startswith("right") else ""
        is_hand = lambda n: "hand" in n or "wrist_yaw" in n
        is_arm = lambda n: any(k in n for k in ("shoulder", "elbow", "wrist_roll", "wrist_pitch"))
        is_leg = lambda n: any(k in n for k in ("hip", "knee", "ankle"))
        is_trunk = lambda n: n.startswith("pelvis") or n.startswith("waist") or n.startswith("torso") or n.startswith("head") or n.startswith("logo")
        auto = set()
        names = sorted(bodies)
        for a in names:
            for b in names:
                if a >= b:
                    continue
                aa, bb = (is_arm(a) and not is_hand(a)), (is_arm(b) and not is_hand(b))
                ha, hb = is_hand(a), is_hand(b)
                f = False
                if aa or bb:                                   # an extra arm link: collides with no other robot link at all, except the hands of the OTHER side
                    other_hand_other_side = (ha and side(a) != side(b)) or (hb and side(a) != side(b))
                    f = not other_hand_other_side
                    if arm_leg_collide and (is_leg(a) or is_leg(b)):   # option: extra arm links also collide with the robot's own leg links (default off = old behaviour)
                        f = False
                elif (is_leg(a) and is_trunk(b)) or (is_leg(b) and is_trunk(a)):
                    f = True
                elif (is_trunk(a) and a.startswith("waist")) or (is_trunk(b) and b.startswith("waist")):
                    f = True
                elif (ha and is_leg(b) and False):
                    f = False
                if f:
                    auto.add((a, b))
        filtered_pairs = sorted(auto) + FILTERED_PAIRS
    # 3. pairs to filter
    for a, bn in filtered_pairs:
        pa, pb = bodies.get(a), bodies.get(bn)
        if pa is None or pb is None:
            continue
        UsdPhysics.FilteredPairsAPI.Apply(pa).CreateFilteredPairsRel().AddTarget(pb.GetPath())
        filtered.append(f"{a}|{bn}")
    if verbose:
        print(f"[colliders] mesh colliders added on {len(added)} links {added}; no mesh found {skipped}; filtered pairs {filtered}", flush=True)
    return {"added": added, "filtered": filtered, "skipped": skipped}


def add_capsules(stage, robot_prim_path: str = "/World/Robot") -> list[str]:
    """Simple entry point (name kept for the callers that expect capsules): adds the missing link colliders (convex hulls of the link meshes, as the
    G1 MJCF collision geoms) and returns the prim paths of the colliders that now exist on those links."""
    from pxr import Usd, UsdPhysics

    info = add_extra_colliders(stage, robot_prim_path)
    out = []
    for pr in stage.Traverse():
        ps = pr.GetPath().pathString
        if ps.startswith(robot_prim_path) and pr.HasAPI(UsdPhysics.CollisionAPI) and "/visuals/" in ps:
            out.append(ps)
    return out
