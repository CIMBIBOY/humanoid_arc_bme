"""Can the simulated G1 Dex3 hand physically touch and grip an object? One Kit job, no stack, no SONIC.

    python.sh scripts/isaac/hand_contact_probe.py --out probe.json

The robot (isaac/robot.py SimG1, the same asset, gains and set_enabled_self_collisions(False)) is bolted to the world at the pelvis (fixed base:
nothing balances, so any contact outcome is the hand's alone), legs and waist at the stand-in default pose, the right arm at a fixed pose.
The object (cup r 0.035 h 0.10 m 0.30 kg, then box 5x5x10 cm 0.10 kg; dynamic, on a small fixed table 2 mm below it) is put at the wrist-frame
position (0.12, 0.045, 0) of right_wrist_yaw_link (the planned pocket). Then
  (0) static + per-link check: collision API / approximation / enabled per hand link from the live stage, and a 1.5 cm probe cube dropped at each
      hand link's origin (a collider that works pushes it out / reports a contact),
  (a) the open hand: link poses relative to the object, min distance link-collision-hull-points to the object, PhysX contact pairs while settling,
  (b) the fixed close (index/middle 0.9, thumb 0/-0.6/-0.9): joint positions, shortfall, object displacement, contact pairs per link,
  (c) the open hand swept through the object by single arm/waist joint moves (both signs): wrist travel, object displacement, contact pairs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--no-table", action="store_true")
args, _ = ap.parse_known_args()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("hand_contact_probe", lidar=False)

POCKET = (0.12, 0.045, 0.0)                                 # object centre in the right_wrist_yaw_link frame (planned pocket)
CLOSE_Q = {"thumb_0": 0.0, "thumb_1": -0.6, "thumb_2": -0.9, "middle_0": 0.9, "middle_1": 0.9, "index_0": 0.9, "index_1": 0.9}
HAND_LINKS = ["right_hand_palm_link", "right_hand_thumb_0_link", "right_hand_thumb_1_link", "right_hand_thumb_2_link",
              "right_hand_middle_0_link", "right_hand_middle_1_link", "right_hand_index_0_link", "right_hand_index_1_link"]


def main() -> dict:
    import numpy as np
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import DynamicCuboid, DynamicCylinder, FixedCuboid
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdPhysics

    from humanoid_arc_bme.isaac import g1_model as M
    from humanoid_arc_bme.isaac.rates import PHYSICS_HZ
    from humanoid_arc_bme.isaac.robot import SimG1
    from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, MOTOR_JOINTS, RIGHT_HAND_JOINTS
    from humanoid_arc_bme.onboard.geometry import quat_to_matrix
    from humanoid_arc_bme.robots.assets import G1_29DOF_USD

    res: dict = {"usd": str(G1_29DOF_USD)}
    world = World(physics_dt=1.0 / PHYSICS_HZ, rendering_dt=1.0 / PHYSICS_HZ, stage_units_in_meters=1.0)
    stage = omni.usd.get_context().get_stage()
    robot = SimG1(str(G1_29DOF_USD), floor_pose=(0.0, 0.0, 0.0))            # pelvis at (0, 0, ROOT_HEIGHT), facing +x
    # fixed base: weld the pelvis to the world where it spawns
    pel = stage.GetPrimAtPath("/World/Robot/pelvis")
    fj = UsdPhysics.FixedJoint.Define(stage, "/World/PelvisWeld")
    fj.CreateBody1Rel().SetTargets([pel.GetPath()])
    fj.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, float(M.ROOT_HEIGHT)))
    fj.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    fj.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    fj.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

    # ------------------------------------------------------------------ the live stage: colliders of the hand links, groups, filters
    static = {}
    for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot"), Usd.TraverseInstanceProxies()):
        nm = str(p.GetPath())
        if "/right_hand/" in nm or "right_wrist_yaw_link" in nm:
            if p.HasAPI(UsdPhysics.CollisionAPI):
                d = {"collisionEnabled": UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()}
                if p.HasAPI(UsdPhysics.MeshCollisionAPI):
                    d["approx"] = UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get()
                if p.IsA(UsdGeom.Gprim):
                    d["type"] = p.GetTypeName()
                    if p.IsA(UsdGeom.Mesh):
                        d["n_points"] = len(UsdGeom.Mesh(p).GetPointsAttr().Get() or [])
                d["physxCollision_attrs"] = {a.GetName(): a.Get() for a in p.GetAttributes() if a.GetName().startswith("physxCollision")}
                d["collisionGroup_rel"] = [str(t) for r in p.GetRelationships() if "collisionGroup" in r.GetName() for t in r.GetTargets()]
                static[nm.replace("/World/Robot/", "")] = d
    res["hand_colliders_live"] = static
    groups, filt = [], []
    for p in stage.Traverse():
        if p.GetTypeName() == "PhysicsCollisionGroup":
            groups.append(str(p.GetPath()))
        for r in p.GetRelationships():
            if "filteredPairs" in r.GetName() and r.GetTargets():
                filt.append((str(p.GetPath()), [str(t) for t in r.GetTargets()]))
    res["collision_groups_in_stage"], res["filtered_pairs_in_stage"] = groups, filt
    res["variants"] = {vs: stage.GetPrimAtPath("/World/Robot").GetVariantSets().GetVariantSet(vs).GetVariantSelection()
                       for vs in stage.GetPrimAtPath("/World/Robot").GetVariantSets().GetNames()} if stage.GetPrimAtPath("/World/Robot").HasVariantSets() else None

    # collision hull points of the hand links in the link frame (for min-distance checks)
    hull_pts = {}
    for ln in HAND_LINKS:
        lp = stage.GetPrimAtPath(f"/World/Robot/right_hand/{ln}")
        inv = UsdGeom.Xformable(lp).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
        pts = []
        for p in Usd.PrimRange(lp, Usd.TraverseInstanceProxies()):
            if p.HasAPI(UsdPhysics.CollisionAPI) and p.IsA(UsdGeom.Mesh):
                m = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * inv
                P = np.array([list(m.Transform(Gf.Vec3d(*map(float, v)))) for v in list(UsdGeom.Mesh(p).GetPointsAttr().Get())[::max(1, len(UsdGeom.Mesh(p).GetPointsAttr().Get()) // 3000)]])
                pts.append(P)
            elif p.HasAPI(UsdPhysics.CollisionAPI) and p.IsA(UsdGeom.Cube):
                s = UsdGeom.Cube(p).GetSizeAttr().Get()
                m = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * inv
                sc = [float(x) for x in Gf.Transform(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).GetScale()]
                pts.append(np.array([list(m.Transform(Gf.Vec3d(sx * s / 2, sy * s / 2, sz * s / 2))) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]))
        hull_pts[ln] = np.vstack(pts) if pts else np.zeros((0, 3))
    res["hull_extent_in_link_frame_m"] = {k: {"min": v.min(0).round(4).tolist(), "max": v.max(0).round(4).tolist(), "n": len(v)} for k, v in hull_pts.items() if len(v)}

    # ------------------------------------------------------------------ contact reports
    pairs: dict = {}
    state = {"on": False}

    def on_contact(headers, data):
        if not state["on"]:
            return
        for h in headers:
            a0, a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)), str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            key = (a0.split("/")[-1], a1.split("/")[-1])
            if h.type.name.endswith("LOST") if hasattr(h.type, "name") else False:
                continue
            e = pairs.setdefault(key, {"frames": 0, "max_impulse": 0.0})
            e["frames"] += 1
            for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                imp = data[i].impulse
                e["max_impulse"] = max(e["max_impulse"], float(math.sqrt(imp[0] ** 2 + imp[1] ** 2 + imp[2] ** 2)))

    sub = get_physx_simulation_interface().subscribe_contact_report_events(on_contact)

    # ------------------------------------------------------------------ objects (made before world.reset so the physics views include them)
    far = np.array([5.0, 5.0, 1.0])
    table = DynamicCuboid("/World/ProbeTable", position=far + 1.0, scale=np.array([0.20, 0.20, 0.02]), mass=50.0, color=np.array([0.55, 0.4, 0.3]))   # kinematic = a fixed table that can be moved through the tensor API
    UsdPhysics.RigidBodyAPI(table.prim).GetKinematicEnabledAttr().Set(True)
    cup = DynamicCylinder("/World/ProbeCup", position=far, radius=0.035, height=0.10, mass=0.30, color=np.array([0.9, 0.9, 0.95]))
    box = DynamicCuboid("/World/ProbeBox", position=far + 0.5, scale=np.array([0.05, 0.05, 0.10]), mass=0.10, color=np.array([0.8, 0.6, 0.2]))
    cube = DynamicCuboid("/World/ProbeCube", position=far + 2.0, scale=np.array([0.015, 0.015, 0.015]), mass=0.005, color=np.array([1.0, 0.0, 0.0]))
    for o in (cup, box, cube):
        p = o.prim
        PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0.0)
    res["object_usd"] = {}
    for nm in ("ProbeCup", "ProbeBox", "ProbeTable"):
        p = stage.GetPrimAtPath(f"/World/{nm}")
        res["object_usd"][nm] = {"collisionEnabled": UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() if p.HasAPI(UsdPhysics.CollisionAPI) else "NO CollisionAPI on prim (may be on child)",
                                 "rigid": p.HasAPI(UsdPhysics.RigidBodyAPI), "kinematic": UsdPhysics.RigidBodyAPI(p).GetKinematicEnabledAttr().Get() if p.HasAPI(UsdPhysics.RigidBodyAPI) else None,
                                 "mass": UsdPhysics.MassAPI(p).GetMassAttr().Get() if p.HasAPI(UsdPhysics.MassAPI) else None,
                                 "child_collision": [str(c.GetPath()) for c in Usd.PrimRange(p) if c.HasAPI(UsdPhysics.CollisionAPI)]}
    world.reset()
    robot.start()
    from isaacsim.core.prims import RigidPrim
    RP = {id(o): RigidPrim(o.prim_path) for o in (cup, box, cube, table)}

    def gp(o):                                                        # pose from the PhysX tensor view (the USD/Fabric read of DynamicCuboid may be stale)
        return np.asarray(RP[id(o)].get_world_poses()[0][0], float)

    def sp(o, pos, quat=None):
        q = np.array([1.0, 0, 0, 0]) if quat is None else np.asarray(quat, float)
        RP[id(o)].set_world_poses(np.asarray(pos, float)[None], q[None])

    def zv(o):
        RP[id(o)].set_velocities(np.zeros((1, 6)))

    art = robot.art
    names = robot.dof_names
    ia = {n: i for i, n in enumerate(names)}
    kp = np.zeros(len(names))
    kd = np.zeros(len(names))
    k29, d29 = M.gains()
    kp[robot.i_motor], kd[robot.i_motor] = k29, d29
    hk, hd = M.gains(M.HAND_JOINTS)
    kp[np.concatenate(robot.i_hand)], kd[np.concatenate(robot.i_hand)] = hk, hd
    art.set_gains(kps=kp[None], kds=kd[None])
    q_hold = np.zeros(len(names))
    q_hold[robot.i_motor] = M.default_pose()
    q_hold[ia["right_shoulder_roll_joint"]] = -0.2
    q_hold[ia["left_shoulder_roll_joint"]] = 0.2
    q_target = q_hold.copy()
    art.set_joint_positions(q_target[None])
    art.set_joint_velocities(np.zeros((1, len(names))))

    def step(n=1):
        for _ in range(n):
            art.set_joint_position_targets(q_target[None])
            world.step(render=False)

    bn = list(art.body_names)

    def link_T(name):
        t = np.asarray(art._physics_view.get_link_transforms())[0][bn.index(name)]
        return np.array(t[:3], float), quat_to_matrix((t[6], t[3], t[4], t[5]))

    def hand_set(q7=None, frac_steps=0):
        for j, v in (CLOSE_Q.items() if q7 == "close" else {k: 0.0 for k in CLOSE_Q}.items()):
            q_target[ia[f"right_hand_{j}_joint"]] = v

    def snap_dist(obj_kind, c, yaw_R, size):
        """Min distance of each hand link's hull points to the object (0 or negative = inside), for a cylinder (r, h) or box."""
        out = {}
        for ln, P in hull_pts.items():
            if not len(P):
                continue
            pw, Rw = link_T(ln)
            W = (Rw @ P.T).T + pw
            L = (yaw_R.T @ (W - c).T).T
            if obj_kind == "cylinder":
                r, h = size
                dr, dz = np.hypot(L[:, 0], L[:, 1]) - r, np.abs(L[:, 2]) - h / 2
                sd = np.where((dr > 0) | (dz > 0), np.hypot(np.maximum(dr, 0), np.maximum(dz, 0)), np.maximum(dr, dz))
            else:
                q = np.abs(L) - np.array(size) / 2
                sd = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
            out[ln] = {"min_dist_cm": round(100 * float(sd.min()), 2), "n_points_inside": int((sd < 0).sum())}
        return out

    step(int(1.5 * PHYSICS_HZ))                                      # settle the pose
    # free-air closure (nothing near the hand): do the fixed targets reach their angles?
    hand_set("close")
    step(int(2.0 * PHYSICS_HZ))
    pq0 = art.get_joint_positions()[0]
    res["free_air_close"] = {"final_q": {j: round(float(pq0[ia[f"right_hand_{j}_joint"]]), 3) for j in CLOSE_Q}, "target_q": CLOSE_Q,
                             "effort_limit_note": "authored maxForce 1.4 (3.45 thumb_0 2.45) N m; drive kp 20 kd 2 from g1_model"}
    hand_set()
    step(int(1.0 * PHYSICS_HZ))
    res["free_air_open_q"] = {j: round(float(art.get_joint_positions()[0][ia[f"right_hand_{j}_joint"]]), 3) for j in CLOSE_Q}

    # ------------------------------------------------------------------ is the Isaac-API object pose read (what pick_skill_sim uses) live?
    box.set_world_pose(np.array([4.0, 4.0, 3.0]), np.array([1.0, 0, 0, 0]))
    z_set = float(np.asarray(box.get_world_pose()[0], float)[2])
    step(int(0.4 * PHYSICS_HZ))
    res["pose_read_check"] = {"set_z": z_set, "api_get_world_pose_z_after_0.4s_freefall": round(float(np.asarray(box.get_world_pose()[0], float)[2]), 4),
                              "physx_tensor_view_z": round(float(gp(box)[2]), 4), "expected_z_free_fall": round(3.0 - 0.5 * 9.81 * 0.4 ** 2, 4)}
    sp(box, far + 0.5)
    zv(box)

    state["on"] = False

    # ------------------------------------------------------------------ (0) per-link probe: a 1.5 cm cube dropped at each hand link's origin
    probe0 = {}
    for ln in HAND_LINKS:
        pw, Rw = link_T(ln)
        pairs.clear()
        sp(cube, pw, np.array([1.0, 0, 0, 0]))
        zv(cube)
        state["on"] = True
        step(10)
        state["on"] = False
        pc = gp(cube)
        probe0[ln] = {"cube_moved_cm": round(100 * float(np.linalg.norm(pc - pw)), 2), "contacts_with": {f"{a}|{b}": v["frames"] for (a, b), v in pairs.items()}}
    sp(cube, far + 2.0, np.array([1.0, 0, 0, 0]))
    zv(cube)
    res["probe_cube_at_link_origin"] = probe0

    # ------------------------------------------------------------------ the pocket trials
    def trial(kind: str):
        obj = cup if kind == "cylinder" else box
        size = (0.035, 0.10) if kind == "cylinder" else (0.05, 0.05, 0.10)
        h = size[1] if kind == "cylinder" else size[2]
        T = {"kind": kind}
        for o in (cup, box):
            sp(o, far + (0.3 if o is box else 0), np.array([1.0, 0, 0, 0]))
        q_target[:] = q_hold
        hand_set()
        step(int(1.0 * PHYSICS_HZ))
        pw, Rw = link_T("right_wrist_yaw_link")
        c = pw + Rw @ np.array(POCKET)
        T["wrist_world"], T["R_wrist_world_rows"] = pw.round(4).tolist(), Rw.round(3).tolist()
        # upright object; yaw from the wrist x axis projected on the floor
        yaw = math.atan2(Rw[1, 0], Rw[0, 0])
        qy = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        Ry = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        c = np.array([c[0], c[1], c[2]])
        if not args.no_table:
            sp(table, np.array([c[0], c[1], c[2] - h / 2 - 0.002 - 0.01]), qy)
        sp(obj, c.copy(), qy if kind == "box" else None)
        zv(obj)
        pairs.clear()
        state["on"] = True
        step(int(0.5 * PHYSICS_HZ))
        c0 = gp(obj)
        T["object_c_start"] = c0.round(4).tolist()
        T["pose_check_usd_read_vs_physx_m"] = (np.asarray(obj.get_world_pose()[0], float) - c0).round(4).tolist()
        T["object_in_wrist_start"] = (Rw.T @ (c0 - pw)).round(4).tolist()
        T["a_open_hand"] = {"links_rel_object_wristframe": {}, "dist": snap_dist(kind, c0, Ry, size),
                            "settle_displacement_cm": round(100 * float(np.linalg.norm(c0 - c)), 2), "contacts": {f"{a}|{b}": v for (a, b), v in pairs.items()}}
        for ln in HAND_LINKS:
            lw, _ = link_T(ln)
            T["a_open_hand"]["links_rel_object_wristframe"][ln] = (Rw.T @ (lw - c0)).round(4).tolist()
        # (b) close
        pairs.clear()
        q_target[:] = q_hold
        hand_set("close")
        tr = []
        for k in range(int(3.0 * PHYSICS_HZ)):
            step()
            if k % 100 == 99:
                pq = art.get_joint_positions()[0]
                tr.append({"t": round((k + 1) / PHYSICS_HZ, 2), "obj_disp_cm": round(100 * float(np.linalg.norm(gp(obj) - c0)), 2),
                           "q": {j: round(float(pq[ia[f"right_hand_{j}_joint"]]), 3) for j in CLOSE_Q}})
        pq = art.get_joint_positions()[0]
        pe = gp(obj)
        pw2, Rw2 = link_T("right_wrist_yaw_link")
        T["b_close"] = {"final_q": {j: round(float(pq[ia[f'right_hand_{j}_joint']]), 3) for j in CLOSE_Q}, "target_q": CLOSE_Q,
                        "shortfall": {j: round(float(CLOSE_Q[j] - pq[ia[f'right_hand_{j}_joint']]), 3) for j in CLOSE_Q},
                        "object_disp_cm": round(100 * float(np.linalg.norm(pe - c0)), 2), "object_dz_cm": round(100 * float(pe[2] - c0[2]), 2),
                        "wrist_drift_cm": round(100 * float(np.linalg.norm(pw2 - pw)), 2), "trace": tr,
                        "dist_closed": snap_dist(kind, pe, Ry, size), "contacts": {f"{a}|{b}": v for (a, b), v in pairs.items()},
                        "links_rel_object_wristframe_closed": {ln: (Rw2.T @ (link_T(ln)[0] - pe)).round(4).tolist() for ln in HAND_LINKS}}
        # (c) palm / finger sweep through the object, hand open, one joint at a time
        sweeps = []
        for jn in ("right_shoulder_roll_joint", "waist_yaw_joint", "right_shoulder_pitch_joint", "right_elbow_joint", "right_shoulder_yaw_joint"):
            for sgn in (+1, -1):
                q_target[:] = q_hold
                hand_set()
                step(int(1.0 * PHYSICS_HZ))
                sp(obj, c.copy(), qy if kind == "box" else None)
                zv(obj)
                step(int(0.4 * PHYSICS_HZ))
                o0 = gp(obj)
                w0, _ = link_T("right_wrist_yaw_link")
                p0, _ = link_T("right_hand_palm_link")
                pairs.clear()
                n_ramp = int(1.5 * PHYSICS_HZ)
                for k in range(n_ramp):
                    q_target[ia[jn]] = q_hold[ia[jn]] + sgn * 0.20 * (k + 1) / n_ramp
                    step()
                step(int(0.3 * PHYSICS_HZ))
                o1 = gp(obj)
                w1, _ = link_T("right_wrist_yaw_link")
                p1, _ = link_T("right_hand_palm_link")
                sweeps.append({"joint": jn, "sign": sgn, "palm_travel_cm": round(100 * float(np.linalg.norm(p1 - p0)), 1),
                               "palm_travel_vec_cm": (100 * (p1 - p0)).round(1).tolist(), "object_disp_cm": round(100 * float(np.linalg.norm(o1 - o0)), 2),
                               "object_disp_vec_cm": (100 * (o1 - o0)).round(2).tolist(), "palm_to_object_start_cm": (100 * (o0 - p0)).round(1).tolist(),
                               "contacts": {f"{a}|{b}": v for (a, b), v in pairs.items()}})
        T["c_sweeps"] = sweeps
        state["on"] = False
        return T

    res["trials"] = [trial("cylinder"), trial("box")]
    return res


FAILED = False
try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, indent=1, default=str))
    print("PROBE_DONE", args.out, flush=True)
except Exception:
    print("PROBE_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
