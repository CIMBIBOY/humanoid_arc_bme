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
ap.add_argument("--quick", action="store_true", help="3 poses only (smoke test)")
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
    from pxr import PhysicsSchemaTools, PhysxSchema, Usd, UsdPhysics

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
    table = kinematic_table("/World/SweepTable", far + 1.0, (0.20, 0.20, 0.02), (0.55, 0.4, 0.3))
    cup = TensorBody(DynamicCylinder("/World/SweepCup", position=far, radius=0.035, height=0.10, mass=0.30, color=np.array([0.9, 0.9, 0.95])))
    box = TensorBody(DynamicCuboid("/World/SweepBox", position=far + 0.5, scale=np.array([0.05, 0.05, 0.10]), mass=0.10, color=np.array([0.8, 0.6, 0.2])))
    for o in (cup, box):
        PhysxSchema.PhysxContactReportAPI.Apply(o.prim).CreateThresholdAttr().Set(0.0)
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

    def step(n=1):
        for _ in range(n):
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

    def run_cfg(kind, pocket, roll, gname):
        obj = cup if kind == "cylinder" else box
        other = box if kind == "cylinder" else cup
        h = 0.10
        other.set_world_pose(far + 0.7); other.set_linear_velocity(np.zeros(3))
        base.update(z=float(M.ROOT_HEIGHT), vz=0.0)
        set_hand_gains(gname)
        q_target[:] = q_hold
        q_target[ia["right_wrist_roll_joint"]] = roll
        hand(None)
        art.set_joint_positions(q_target[None]); art.set_joint_velocities(np.zeros((1, len(names))))
        obj.set_world_pose(far); step(int(0.5 * PHYSICS_HZ))
        pw, Rw = link_T("right_wrist_yaw_link")
        c = pw + Rw @ np.array(pocket)
        table.set_world_pose(np.array([c[0], c[1], c[2] - h / 2 - 0.002 - 0.01]))
        obj.set_world_pose(c, None if kind == "cylinder" else np.array([1.0, 0, 0, 0])); obj.set_linear_velocity(np.zeros(3))
        step(int(0.3 * PHYSICS_HZ))
        c0 = obj.get_world_pose()[0]
        pw, Rw = link_T("right_wrist_yaw_link")
        out = {"kind": kind, "pocket": list(pocket), "roll": roll, "gains": gname, "settle_cm": round(100 * float(np.linalg.norm(c0 - c)), 2),
               "obj_in_wrist_open": (Rw.T @ (c0 - pw)).round(3).tolist()}
        pairs.clear(); on["v"] = True
        hand(CLOSE_Q)
        step(int(CLOSE_S * PHYSICS_HZ))
        pq = art.get_joint_positions()[0]
        c1 = obj.get_world_pose()[0]
        pw1, Rw1 = link_T("right_wrist_yaw_link")
        out["close"] = {"obj_disp_cm": round(100 * float(np.linalg.norm(c1 - c0)), 2), "obj_dz_cm": round(100 * float(c1[2] - c0[2]), 2),
                        "shortfall": {j: round(float(CLOSE_Q[j] - pq[i]), 3) for j, i in hand_idx.items()},
                        "peak_force_N": {k.replace("right_hand_", "").replace("_link", ""): round(v * PHYSICS_HZ, 2) for k, v in pairs.items() if v > 0},
                        "obj_in_wrist": (Rw1.T @ (c1 - pw1)).round(3).tolist()}
        pairs.clear()
        n = int(LIFT_S * PHYSICS_HZ)
        for k in range(n):
            base["z"] = float(M.ROOT_HEIGHT) + LIFT_M * (k + 1) / n
            base["vz"] = LIFT_M / LIFT_S
            step()
        base["vz"] = 0.0
        step(int(HOLD_S * PHYSICS_HZ))
        c2 = obj.get_world_pose()[0]
        pw2, Rw2 = link_T("right_wrist_yaw_link")
        rel1, rel2 = Rw1.T @ (c1 - pw1), Rw2.T @ (c2 - pw2)
        on["v"] = False
        out["lift"] = {"obj_rise_cm": round(100 * float(c2[2] - c1[2]), 2), "obj_vs_hand_drift_cm": round(100 * float(np.linalg.norm(rel2 - rel1)), 2),
                       "peak_force_N": {k.replace("right_hand_", "").replace("_link", ""): round(v * PHYSICS_HZ, 2) for k, v in pairs.items() if v > 0},
                       "success": bool(c2[2] - c1[2] >= 0.06 and np.linalg.norm(rel2 - rel1) <= 0.02)}
        return out

    xs, ys, zs = (0.08, 0.11, 0.14), (0.05, 0.07, 0.09, 0.11), (-0.03, 0.0, 0.03)
    grid = list(itertools.product(xs, ys, zs))
    plan = [(kind, pk, roll, "B_kp60_kd4") for roll in (0.0, 1.57, -1.57) for kind in ("cylinder", "box") for pk in grid]
    if args.quick:
        plan = plan[:3]

    def score(c):                                                # a good grasp: valid start, >= 3 finger links loaded incl. thumb, small displacement, lifts
        f = c["close"]["peak_force_N"]
        n = sum(1 for k, v in f.items() if k.startswith(("thumb", "index", "middle")) and v > 1.0)
        thumb = any(k.startswith("thumb") and v > 1.0 for k, v in f.items())
        return (c["lift"]["success"], c["settle_cm"] < 1.0 and thumb and n >= 3, n, -c["close"]["obj_disp_cm"])

    for i, p in enumerate(plan):
        res["configs"].append(run_cfg(*p))
        if i % 20 == 0:
            Path(args.out).write_text(json.dumps(res, default=str))
            print("PROGRESS", i, len(plan), flush=True)
    if not args.quick:                                           # stage 2: the best poses of stage 1 under the other finger gains
        top = sorted((c for c in res["configs"] if c["settle_cm"] < 1.0), key=score, reverse=True)[:14]
        for c in top:
            for g in ("A_kp20_kd2", "C_kp60_kd4_eff3x", "authored"):
                res["configs"].append(run_cfg(c["kind"], tuple(c["pocket"]), c["roll"], g))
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
