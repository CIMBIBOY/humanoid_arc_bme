"""Can the simulated G1 Dex3 hand physically touch and grip an object? One Kit job, no stack, no SONIC.

    python.sh scripts/isaac/hand_grasp_sweep.py --out sweep.json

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
ap.add_argument("--quick", action="store_true", help="3 configs only (smoke test)")
ap.add_argument("--finger-mu", type=float, default=None, help="bind a material with this static=dynamic friction to every right-hand collider")
ap.add_argument("--finger-combine", default="average")
ap.add_argument("--contact-offset", type=float, default=None, help="physxCollision:contactOffset on the right-hand colliders (m)")
ap.add_argument("--rest-offset", type=float, default=None)
ap.add_argument("--dump", default=None, help="write the physics dump of our scene (phys_dump.py) to this json and exit")
ap.add_argument("--old-offsets", action="store_true", help="clear the Isaac-API contactOffset/restOffset/torsional patch authored on the object and table (old env authors none)")
ap.add_argument("--ccd-off", action="store_true")
ap.add_argument("--table-mu", type=float, default=None)
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--arm-effort", type=float, default=None, help="override max effort (N m) of every arm and waist joint (old demo: 300 arms, waist 88/50/50)")
ap.add_argument("--wrist-hold", type=float, default=0.0, help="closed-loop task-space wrist hold gain (Pink-IK-like: arm joint targets integrate the wrist pose error each step); 0 = fixed joint targets")
ap.add_argument("--arm-kp-scale", type=float, default=1.0)
ap.add_argument("--plan", default="factors", choices=("factors", "combo", "gains2", "enclose", "old"))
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



GAINS = {   # name: (kp, kd, effort multiplier or None = authored); authored drive read from the USD (per degree there) is added in main()
    "A_kp20_kd2": (20.0, 2.0, 1.0), "B_kp60_kd4": (60.0, 4.0, 1.0), "C_kp60_kd4_eff3x": (60.0, 4.0, 3.0),
    "D_kp20_eff100": (20.0, 2.0, 71.0), "E_kp100_kd10_eff100": (100.0, 10.0, 71.0), "F_kp1000_kd20_eff100": (1000.0, 20.0, 71.0), "G_kp100_kd10_eff10": (100.0, 10.0, 7.0), "H_kp20_kd2_eff300": (20.0, 2.0, 214.0),
}
LIFT_M, LIFT_S, HOLD_S, CLOSE_S = 0.08, 1.0, 1.0, 1.5


def main() -> dict:
    import itertools
    import numpy as np
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import DynamicCuboid, DynamicCylinder
    from isaacsim.core.prims import RigidPrim
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdPhysics

    from humanoid_arc_bme.isaac import g1_model as M
    from humanoid_arc_bme.isaac.bodies import TensorBody, kinematic_table
    from humanoid_arc_bme.isaac.rates import PHYSICS_HZ
    from humanoid_arc_bme.isaac.robot import SimG1
    from humanoid_arc_bme.onboard.geometry import quat_to_matrix
    from humanoid_arc_bme.robots.assets import G1_29DOF_USD

    res: dict = {"close_q": CLOSE_Q, "lift_m": LIFT_M, "configs": []}
    world = World(physics_dt=1.0 / PHYSICS_HZ, rendering_dt=1.0 / PHYSICS_HZ, stage_units_in_meters=1.0)
    stage = omni.usd.get_context().get_stage()
    robot = SimG1(str(G1_29DOF_USD), floor_pose=(0.0, 0.0, 0.0))
    far = np.array([5.0, 5.0, 1.0])
    table = kinematic_table("/World/SweepTable", far + 1.0, (0.30, 0.30, 0.02), (0.55, 0.4, 0.3))
    from isaacsim.core.api.materials import PhysicsMaterial
    boxes = {}
    for mu in (0.5, 1.0, 1.5):
        for comb in ("average", "max", "multiply"):
            key = f"mu{mu}_{comb}"
            mat = PhysicsMaterial(f"/World/Mat_{key.replace('.', 'p')}", static_friction=mu, dynamic_friction=mu, restitution=0.0)
            PhysxSchema.PhysxMaterialAPI.Apply(mat.prim).CreateFrictionCombineModeAttr().Set(comb)
            boxes[key] = TensorBody(DynamicCuboid(f"/World/SweepBox_{key.replace('.', 'p')}", position=far + 0.5 + 0.1 * len(boxes), scale=np.array([0.05, 0.05, 0.10]), mass=0.10,
                                                  color=np.array([0.8, 0.6, 0.2]), physics_material=mat))
            PhysxSchema.PhysxContactReportAPI.Apply(boxes[key].prim).CreateThresholdAttr().Set(0.0)
    if args.finger_mu is not None or args.contact_offset is not None or args.rest_offset is not None:
        from pxr import UsdShade
        fmat = None
        if args.finger_mu is not None:
            fmat = PhysicsMaterial("/World/FingerMat", static_friction=args.finger_mu, dynamic_friction=args.finger_mu, restitution=0.0)
            PhysxSchema.PhysxMaterialAPI.Apply(fmat.prim).CreateFrictionCombineModeAttr().Set(args.finger_combine)
        for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot/right_hand"), Usd.TraverseInstanceProxies()):
            if p.HasAPI(UsdPhysics.CollisionAPI):
                if fmat is not None:
                    UsdShade.MaterialBindingAPI.Apply(p).Bind(UsdShade.Material(fmat.prim), UsdShade.Tokens.strongerThanDescendants, "physics")
                if args.contact_offset is not None or args.rest_offset is not None:
                    api = PhysxSchema.PhysxCollisionAPI.Apply(p)
                    if args.contact_offset is not None: api.CreateContactOffsetAttr().Set(args.contact_offset)
                    if args.rest_offset is not None: api.CreateRestOffsetAttr().Set(args.rest_offset)
    res["cli"] = {k: v for k, v in vars(args).items() if k != "out"}
    if args.old_offsets:
        for pth in [f"/World/SweepBox_{k.replace('.', 'p')}" for k in boxes] + ["/World/SweepTable"]:
            pr = stage.GetPrimAtPath(pth)
            for an in ("physxCollision:contactOffset", "physxCollision:restOffset", "physxCollision:torsionalPatchRadius", "physxCollision:minTorsionalPatchRadius"):
                if pr.HasAttribute(an):
                    pr.GetAttribute(an).Clear()
    if args.table_mu is not None:
        from pxr import UsdShade
        tm = PhysicsMaterial("/World/TableMat", static_friction=args.table_mu, dynamic_friction=args.table_mu, restitution=0.0)
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath("/World/SweepTable")).Bind(UsdShade.Material(tm.prim), UsdShade.Tokens.strongerThanDescendants, "physics")
    if args.ccd_off:
        for pr in stage.Traverse():
            if pr.GetTypeName() == "PhysicsScene":
                PhysxSchema.PhysxSceneAPI.Apply(pr).CreateEnableCCDAttr().Set(False)
    # authored hand drive (USD angular drive units are per DEGREE)
    authored = {}
    for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot/right_hand/joints"), Usd.TraverseInstanceProxies()):
        if p.HasAttribute("drive:angular:physics:stiffness"):
            j = p.GetName().replace("right_hand_", "").replace("_joint", "")
            authored[j] = (p.GetAttribute("drive:angular:physics:stiffness").Get() * 180 / math.pi, p.GetAttribute("drive:angular:physics:damping").Get() * 180 / math.pi,
                           p.GetAttribute("drive:angular:physics:maxForce").Get())
    res["authored_hand_drive_per_rad"] = {k: [round(v[0], 3), round(v[1], 4), v[2]] for k, v in authored.items()}
    pairs: dict = {}
    on = {"v": False}

    def on_contact(headers, data):
        if not on["v"]:
            return
        for h in headers:
            a0, a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)).split("/")[-1], str(PhysicsSchemaTools.intToSdfPath(h.actor1)).split("/")[-1]
            link = a0 if a1.startswith("Sweep") else a1
            if not link.startswith("right_hand") and link != "right_wrist_yaw_link":
                continue
            e = pairs.setdefault(link, 0.0)
            imp = 0.0
            for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                v = data[i].impulse
                imp += math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
            pairs[link] = max(e, imp)

    sub = get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
    world.reset()
    robot.start()
    art = robot.art
    names = robot.dof_names
    if args.dump:
        import sys as _s
        _s.path.insert(0, str(Path(__file__).resolve().parent))
        from phys_dump import dump_stage
        D = dump_stage(stage, "/World/Robot", "/World/SweepBox_mu1p5_average", "/World/SweepTable", extra=("/World/Ground",))
        hi = [i for i, n in enumerate(names) if n.startswith("right_hand")]
        kp_, kd_ = art.get_gains()
        mf = art.get_max_efforts(); mv = art.get_max_joint_velocities() if hasattr(art, "get_max_joint_velocities") else None
        D["tensor_dof"] = {"stiffness": {names[i]: float(np.asarray(kp_)[0][i]) for i in hi}, "damping": {names[i]: float(np.asarray(kd_)[0][i]) for i in hi},
                           "max_forces": {names[i]: float(np.asarray(mf)[0][i]) for i in hi}, "armature": {names[i]: float(np.asarray(art.get_armatures())[0][i]) for i in hi}}
        D["sim_cfg"] = {"physics_hz": PHYSICS_HZ}
        Path(args.dump).write_text(json.dumps(D, indent=1, default=str))
        return {"dump": args.dump}
    ia = {n: i for i, n in enumerate(names)}
    hand_idx = {j: ia[f"right_hand_{j}_joint"] for j in CLOSE_Q}
    kp = np.zeros(len(names)); kd = np.zeros(len(names))
    k29, d29 = M.gains()
    kp[robot.i_motor], kd[robot.i_motor] = k29, d29
    max_eff0 = np.asarray(art.get_max_efforts())[0].copy()

    def set_hand_gains(name):
        k, d = kp.copy(), kd.copy()
        eff = max_eff0.copy()
        if name == "authored":
            for j, i in hand_idx.items():
                k[i], d[i] = authored[j][0], authored[j][1]
        else:
            kk, dd, em = GAINS[name]
            for j, i in hand_idx.items():
                k[i], d[i] = kk, dd
                eff[i] = max_eff0[i] * em
        for i in np.concatenate(robot.i_hand):
            if k[i] == 0.0 and i not in hand_idx.values():
                k[i], d[i] = 20.0, 2.0
        if args.arm_effort is not None:
            for n_, i in ia.items():
                if "shoulder" in n_ or "elbow" in n_ or "wrist" in n_ or "waist" in n_:
                    eff[i] = args.arm_effort
        for n_, i in ia.items():
            if "shoulder" in n_ or "elbow" in n_ or "wrist" in n_ or "waist" in n_:
                k[i] *= args.arm_kp_scale; d[i] *= args.arm_kp_scale
        art.set_gains(kps=k[None], kds=d[None])
        art.set_max_efforts(eff[None])

    q_hold = np.zeros(len(names))
    q_hold[robot.i_motor] = M.default_pose()
    q_hold[ia["right_shoulder_roll_joint"]] = -0.2
    q_hold[ia["left_shoulder_roll_joint"]] = 0.2
    base = {"z": float(M.ROOT_HEIGHT), "vz": 0.0}
    qid = np.array([[1.0, 0, 0, 0]])
    q_target = q_hold.copy()
    bn = list(art.body_names)
    LINKS = HAND_LINKS + ["right_wrist_yaw_link"]

    hold = {"on": False, "p": None, "R": None}
    arm_idx = [ia[f"right_{j}_joint"] for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]

    Jcal = {}

    def calibrate_J():
        """6x7 task Jacobian of the right wrist (world frame: dx, dy, dz, small rotation vector) by finite differences on the physics (hand open, arm at q_hold)."""
        def pose():
            p_, R_ = link_T("right_wrist_yaw_link")
            return p_.copy(), R_.copy()
        q_target[:] = q_hold; q_target[ia["right_wrist_roll_joint"]] = 0.2
        hand(None); art.set_joint_positions(q_target[None]); art.set_joint_velocities(np.zeros((1, len(names))))
        step(int(0.5 * PHYSICS_HZ))
        p0_, R0_ = pose()
        J = np.zeros((6, 7))
        for c_, i in enumerate(arm_idx):
            q_target[i] += 0.03
            step(int(0.4 * PHYSICS_HZ))
            p1_, R1_ = pose()
            dR = R1_ @ R0_.T
            rv = 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
            J[:, c_] = np.concatenate([(p1_ - p0_), rv]) / 0.03
            q_target[i] -= 0.03
            step(int(0.4 * PHYSICS_HZ))
        Jcal["J"] = J

    def hold_update():
        pw_, Rw_ = link_T("right_wrist_yaw_link")
        Jm = Jcal["J"]
        ep = hold["p"] - pw_
        Rt = hold["R"]
        dR = Rt @ Rw_.T
        er = 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
        e = np.concatenate([ep, er])
        dq = Jm.T @ np.linalg.solve(Jm @ Jm.T + 1e-4 * np.eye(6), e)
        q_target[arm_idx] += np.clip(args.wrist_hold * dq, -0.004, 0.004)
        hold["dbg"] = {"ep_cm": (100 * ep).round(2).tolist(), "er": er.round(3).tolist(), "dq_max": float(np.abs(dq).max())}

    def step(n=1):
        for _ in range(n):
            if hold["on"] and args.wrist_hold > 0:
                hold["p"] = hold["p0"] + np.array([0.0, 0.0, base["z"] - float(M.ROOT_HEIGHT)]) if False else hold["p"]
                hold_update()
            art.set_world_poses(np.array([[0.0, 0.0, base["z"]]]), qid)
            art.set_velocities(np.array([[0.0, 0.0, base["vz"], 0.0, 0.0, 0.0]]))
            art.set_joint_position_targets(q_target[None])
            world.step(render=False)

    def link_T(name):
        t = np.asarray(art._physics_view.get_link_transforms())[0][bn.index(name)]
        return np.array(t[:3], float), quat_to_matrix((t[6], t[3], t[4], t[5]))

    def hand(q):
        for j, i in hand_idx.items():
            q_target[i] = q.get(j, 0.0) if q else 0.0

    GMAP = {"H": "H_kp20_kd2_eff300", "D": "D_kp20_eff100", "E": "E_kp100_kd10_eff100", "F": "F_kp1000_kd20_eff100", "G": "G_kp100_kd10_eff10", "A": "A_kp20_kd2", "B": "B_kp60_kd4", "C": "C_kp60_kd4_eff3x", "auth": "authored"}
    CLOSE_RAMP_S = 1.0
    DESCEND_S, DESC_H = 1.5, 0.15

    def run_cfg(c):
        pocket, gname, mu_key = c.get("pocket", (0.12, 0.045, 0.0)), GMAP[c.get("gains", "A")], c.get("mu", "mu0.5_average")
        approach, iters, roll = c.get("approach", "teleport"), c.get("iters", (8, 4)), c.get("roll", 0.0)
        obj = boxes[mu_key]
        for k2, o in boxes.items():
            if o is not obj:
                o.set_world_pose(far + 0.7 + 0.1 * list(boxes).index(k2)); o.set_linear_velocity(np.zeros(3))
        art.set_solver_position_iteration_counts(np.array([iters[0]])); art.set_solver_velocity_iteration_counts(np.array([iters[1]]))
        base.update(z=float(M.ROOT_HEIGHT), vz=0.0)
        set_hand_gains(gname)
        q_target[:] = q_hold
        q_target[ia["right_wrist_roll_joint"]] = roll
        hand(None)
        art.set_joint_positions(q_target[None]); art.set_joint_velocities(np.zeros((1, len(names))))
        obj.set_world_pose(far); step(int(0.5 * PHYSICS_HZ))
        pw, Rw = link_T("right_wrist_yaw_link")
        cpos = pw + Rw @ np.array(pocket)
        table.set_world_pose(np.array([cpos[0], cpos[1], cpos[2] - 0.05 - 0.002 - 0.01]))
        obj.set_world_pose(cpos, np.array([1.0, 0, 0, 0])); obj.set_linear_velocity(np.zeros(3))
        out = dict(c)
        if approach == "descend":                                  # the old demo: hand 0.15 m above, comes down 1.5 s onto the object, then closes
            base["z"] = float(M.ROOT_HEIGHT) + DESC_H
            obj.set_world_pose(cpos, np.array([1.0, 0, 0, 0]))
            step(int(0.2 * PHYSICS_HZ))
            n = int(DESCEND_S * PHYSICS_HZ)
            for k in range(n):
                x = (k + 1) / n; s_ = x * x * (3 - 2 * x)
                base["z"] = float(M.ROOT_HEIGHT) + DESC_H * (1 - s_)
                base["vz"] = -DESC_H * 6 * x * (1 - x) / DESCEND_S
                step()
            step(int(0.2 * PHYSICS_HZ))
        else:
            step(int(0.3 * PHYSICS_HZ))
        c0 = obj.get_world_pose()[0]
        pw, Rw = link_T("right_wrist_yaw_link")
        hold["p0"], hold["p"], hold["R"], hold["on"] = pw.copy(), pw.copy(), Rw.copy(), True
        out.update(R_wrist_z_up=round(float(Rw[2, 2]), 3), R_wrist_y_z=round(float(Rw[2, 1]), 3), settle_cm=round(100 * float(np.linalg.norm(c0 - cpos)), 2), obj_in_wrist_open=(Rw.T @ (c0 - pw)).round(3).tolist())
        pairs.clear(); on["v"] = True
        n = int(CLOSE_RAMP_S * PHYSICS_HZ)
        for k in range(n):                                        # smoothstep ramp of all seven joints together, as the old demo
            x = (k + 1) / n; s_ = x * x * (3 - 2 * x)
            hand({j: v * s_ for j, v in CLOSE_Q.items()})
            step()
        step(int(0.5 * PHYSICS_HZ))
        pq = art.get_joint_positions()[0]
        c1 = obj.get_world_pose()[0]
        pw1, Rw1 = link_T("right_wrist_yaw_link")
        qo = RP_get(obj)
        out["obj_in_wrist_closed"] = (Rw1.T @ (c1 - pw1)).round(4).tolist()
        out["z_world"] = {"obj_open": round(float(c0[2]), 4), "obj_closed": round(float(c1[2]), 4), "table_closed": round(float(table.get_world_pose()[0][2]), 4), "wrist_open": round(float(pw[2]), 4), "wrist_closed": round(float(pw1[2]), 4)}
        out["arm_max_effort_right"] = {n_: round(float(np.asarray(art.get_max_efforts())[0][i]), 1) for n_, i in ia.items() if n_.startswith("right_") and ("shoulder" in n_ or "elbow" in n_ or "wrist" in n_)}
        out["wrist_rise_cm_during_close"] = round(100 * float(pw1[2] - pw[2]), 2)
        out["hold_dbg"] = hold.get("dbg")
        out["obj_tilt_deg"] = round(math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (qo[1] ** 2 + qo[2] ** 2))))), 1)
        out["q_closed"] = {j: round(float(pq[i]), 3) for j, i in hand_idx.items()}
        out["links_in_wrist_closed"] = {ln: (Rw1.T @ (link_T(ln)[0] - pw1)).round(3).tolist() for ln in HAND_LINKS}
        out["close"] = {"obj_disp_cm": round(100 * float(np.linalg.norm(c1 - c0)), 2), "shortfall": {j: round(float(CLOSE_Q[j] - pq[i]), 3) for j, i in hand_idx.items()},
                        "peak_force_N": {k.replace("right_hand_", "").replace("_link", ""): round(v * PHYSICS_HZ, 1) for k, v in pairs.items() if v > 0}}
        pairs.clear()
        lift_m, lift_s = 0.15, 1.5                                 # old demo lifts to 'above_pick' = 0.15 m in 1.5 s
        z0 = base["z"]
        n = int(lift_s * PHYSICS_HZ)
        for k in range(n):
            x = (k + 1) / n; s_ = x * x * (3 - 2 * x)
            base["z"] = z0 + lift_m * s_
            hold["p"] = hold["p0"] + np.array([0.0, 0.0, base["z"] - z0])
            base["vz"] = lift_m * 6 * x * (1 - x) / lift_s                  # d/dt of the smoothstep: the root carries its velocity, so contacts see a moving hand
            step()
            if k % 50 == 0:
                pwt, _R = link_T("right_wrist_yaw_link"); pqt = art.get_joint_positions()[0]
                out.setdefault("lift_trace", []).append({"t": round(k / PHYSICS_HZ, 2), "obj_z": round(float(obj.get_world_pose()[0][2]), 3), "wrist_z": round(float(pwt[2]), 3),
                                                        "q": {j: round(float(pqt[i]), 2) for j, i in hand_idx.items()}})
        base["vz"] = 0.0
        step(int(0.5 * PHYSICS_HZ))
        c2 = obj.get_world_pose()[0]
        pw2, Rw2 = link_T("right_wrist_yaw_link")
        rel1, rel2 = Rw1.T @ (c1 - pw1), Rw2.T @ (c2 - pw2)
        on["v"] = False
        hold["on"] = False
        out["lift"] = {"obj_rise_cm": round(100 * float(c2[2] - c1[2]), 2), "hand_rise_cm": round(100 * float(pw2[2] - pw1[2]), 2),
                       "obj_vs_hand_drift_cm": round(100 * float(np.linalg.norm(rel2 - rel1)), 2),
                       "success": bool(c2[2] - c1[2] >= 0.06 and np.linalg.norm(rel2 - rel1) <= 0.02)}
        return out

    # ---- hull points of the hand links in the link frame (collision meshes of the live stage)
    hull_pts = {}
    for ln in HAND_LINKS:
        lp = stage.GetPrimAtPath(f"/World/Robot/right_hand/{ln}")
        inv = UsdGeom.Xformable(lp).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
        pts = []
        for p in Usd.PrimRange(lp, Usd.TraverseInstanceProxies()):
            if p.HasAPI(UsdPhysics.CollisionAPI) and p.IsA(UsdGeom.Mesh):
                m = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * inv
                raw = list(UsdGeom.Mesh(p).GetPointsAttr().Get())
                pts.append(np.array([list(m.Transform(Gf.Vec3d(*map(float, v)))) for v in raw[::max(1, len(raw) // 1500)]]))
            elif p.HasAPI(UsdPhysics.CollisionAPI) and p.IsA(UsdGeom.Cube):
                sz = UsdGeom.Cube(p).GetSizeAttr().Get()
                m = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * inv
                pts.append(np.array([list(m.Transform(Gf.Vec3d(sx * sz / 2, sy * sz / 2, sz2 * sz / 2))) for sx in (-1, 1) for sy in (-1, 1) for sz2 in (-1, 1)]))
        hull_pts[ln] = np.vstack(pts)

    def hand_points_in_wrist():
        pw_, Rw_ = link_T("right_wrist_yaw_link")
        out_ = {}
        for ln, P in hull_pts.items():
            lw, Rl = link_T(ln)
            out_[ln] = (Rw_.T @ ((Rl @ P.T).T + lw - pw_).T).T
        return out_

    def enclose_search():
        base.update(z=float(M.ROOT_HEIGHT), vz=0.0)
        set_hand_gains("E_kp100_kd10_eff100")
        q_target[:] = q_hold; q_target[ia["right_wrist_roll_joint"]] = 0.2
        hand(None); art.set_joint_positions(q_target[None]); art.set_joint_velocities(np.zeros((1, len(names))))
        step(int(0.8 * PHYSICS_HZ))
        Po = hand_points_in_wrist()
        hand(CLOSE_Q); step(int(1.5 * PHYSICS_HZ))
        Pc = hand_points_in_wrist()
        half = np.array([0.025, 0.025, 0.05])
        def sd(P, c):                                    # signed distance of points to the box centred c (wrist frame axes)
            q = np.abs(P - c) - half
            return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
        cands = []
        for x in np.arange(0.06, 0.2001, 0.01):
            for y in np.arange(-0.04, 0.1201, 0.01):
                for z in np.arange(-0.04, 0.0401, 0.01):
                    c = np.array([x, y, z])
                    if min(sd(P, c).min() for P in Po.values()) < 0.002:          # must be free in the OPEN hand (start of the close)
                        continue
                    dc = {ln: float(sd(P, c).min()) for ln, P in Pc.items()}
                    if min(dc.values()) < -0.004:                                   # closed hand may not be deep inside the object
                        continue
                    near = [ln for ln, v in dc.items() if v < 0.006 and ln != "right_hand_palm_link"]
                    thumb = any("thumb" in ln for ln in near)
                    fing = sum(1 for ln in near if ("index" in ln or "middle" in ln))
                    if thumb and fing >= 2:
                        cands.append((len(near), -sum(max(v, 0) for ln, v in dc.items() if ln in near), [round(x, 3), round(y, 3), round(z, 3)], {k.replace("right_hand_", "").replace("_link", ""): round(v * 100, 1) for k, v in dc.items()}))
        cands.sort(key=lambda t: (-t[0], -t[1]))
        return cands

    def RP_get(o):
        return np.asarray(o.rp.get_world_poses()[1][0], float)

    OLD = (0.12, 0.045, 0.0)
    plan = []
    if args.plan == "factors":
        for ap_ in ("teleport", "descend"):
            for mu in ("mu0.5_average", "mu1.0_average", "mu1.5_average", "mu1.5_max", "mu1.5_multiply", "mu1.0_max"):
                plan.append({"approach": ap_, "mu": mu, "gains": "A"})
        for g in ("B", "C", "auth"):
            for mu in ("mu0.5_average", "mu1.5_average"):
                plan.append({"approach": "descend", "mu": mu, "gains": g})
        for it in ((16, 4), (32, 8)):
            plan.append({"approach": "descend", "mu": "mu1.5_average", "gains": "A", "iters": it})
        for pk in ((0.14, 0.05, 0.0), (0.14, 0.07, -0.03), (0.11, 0.07, 0.03), (0.13, 0.045, 0.0), (0.12, 0.06, 0.0)):
            for mu in ("mu0.5_average", "mu1.5_average"):
                plan.append({"approach": "descend", "mu": mu, "gains": "A", "pocket": pk})
    if args.plan == "combo":
        for roll in (0.1, 0.2, 0.3, -0.2):
            for pk in (OLD, (0.12, 0.06, 0.0)):
                plan.append({"approach": "descend", "mu": "mu1.5_average", "gains": "A", "roll": roll, "pocket": pk})
    if args.plan == "gains2":
        for g in ("D", "E", "F", "G"):
            for mu in ("mu0.5_average", "mu1.5_average"):
                for pk in (OLD, (0.14, 0.05, 0.0), (0.12, 0.06, 0.0)):
                    plan.append({"approach": "descend", "mu": mu, "gains": g, "pocket": pk})
    if args.plan == "old":
        for pk in (OLD, (0.11, 0.09, 0.0), (0.17, 0.09, 0.0), (0.14, 0.05, 0.0)):
            for g in ("A", "H"):
                plan.append({"approach": "descend", "mu": "mu1.5_average", "gains": g, "pocket": pk, "roll": 0.2})
    if args.plan == "enclose":
        cands = enclose_search()
        res["enclose_candidates_top"] = cands[:25]
        res["enclose_n"] = len(cands)
        print("ENCLOSE", len(cands), cands[:5], flush=True)
        for cnd in cands[:8]:
            for g in ("E", "D"):
                plan.append({"approach": "descend", "mu": "mu1.5_average", "gains": g, "pocket": tuple(cnd[2]), "roll": 0.2})
    if args.quick:
        plan = plan[:3]
    if args.wrist_hold > 0:
        calibrate_J()
        res["J_wrist"] = Jcal["J"].round(3).tolist()
    for i, c in enumerate(plan):
        res["configs"].append(run_cfg(c))
        print("PROGRESS", i, len(plan), flush=True)
    Path(args.out).write_text(json.dumps(res, default=str))
    return res


FAILED = False
try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, indent=1, default=str))
    print("SWEEP_DONE", args.out, flush=True)
except Exception:
    print("SWEEP_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
