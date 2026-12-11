"""Dump the Dex3 right hand's collision points in the right_wrist_yaw_link frame, open and at several closures. One Kit job, no SONIC.

    python.sh scripts/isaac/hand_hull_dump.py --out config/dex3_right_hand_hull.json

The robot (isaac/robot.py SimG1, the same asset as every other run) is held still with the arm at the stand-in default; only the hand joints
move. For each closure c in CLOSURES the seven hand joints are driven to c * GRIP_Q (the pick skill's top_grip_q, Dex3 order thumb_0..2,
middle_0..1, index_0..1) with no object, so the result is the free closing path. Every collision mesh / cube point of every right-hand link
is expressed in the wrist frame and written per link (subsampled to <= 300 points per link). The pick skill uses this file to place the
pocket for an object of any size (onboard/manipulation/hand_hull.py): open-hand clearance on the way in, finger contact on the close.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
args, _ = ap.parse_known_args()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("hand_hull_dump", lidar=False)

GRIP_Q = {"thumb_0": 0.0, "thumb_1": -0.6, "thumb_2": -0.9, "middle_0": 0.9, "middle_1": 0.9, "index_0": 0.9, "index_1": 0.9}
CLOSURES = (0.0, 0.25, 0.5, 0.75, 1.0)
LINKS = ["right_hand_palm_link", "right_hand_thumb_0_link", "right_hand_thumb_1_link", "right_hand_thumb_2_link",
         "right_hand_middle_0_link", "right_hand_middle_1_link", "right_hand_index_0_link", "right_hand_index_1_link"]
MAX_PTS = 300


def main() -> dict:
    import numpy as np
    import omni.usd
    from isaacsim.core.api import World
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from humanoid_arc_bme.isaac import g1_model as M
    from humanoid_arc_bme.isaac.rates import PHYSICS_HZ
    from humanoid_arc_bme.isaac.robot import SimG1
    from humanoid_arc_bme.onboard.geometry import quat_to_matrix
    from humanoid_arc_bme.robots.assets import G1_29DOF_USD

    world = World(physics_dt=1.0 / PHYSICS_HZ, rendering_dt=1.0 / PHYSICS_HZ, stage_units_in_meters=1.0)
    stage = omni.usd.get_context().get_stage()
    robot = SimG1(str(G1_29DOF_USD), floor_pose=(0.0, 0.0, 0.0))
    world.reset()
    robot.start()
    art = robot.art
    names = list(art.dof_names)
    ia = {n: i for i, n in enumerate(names)}
    bn = list(art.body_names)

    kp, kd = np.zeros(len(names)), np.zeros(len(names))
    k29, d29 = M.gains()
    kp[robot.i_motor], kd[robot.i_motor] = k29, d29
    for i in np.concatenate(robot.i_hand):
        kp[i], kd[i] = 20.0, 2.0
    art.set_gains(kps=kp[None], kds=kd[None])
    q_target = np.zeros(len(names))
    q_target[robot.i_motor] = M.default_pose()
    root = np.array([[0.0, 0.0, float(M.ROOT_HEIGHT)]])
    qid = np.array([[1.0, 0.0, 0.0, 0.0]])

    def step(n: int) -> None:
        for _ in range(n):
            art.set_world_poses(root, qid)
            art.set_velocities(np.zeros((1, 6)))
            art.set_joint_position_targets(q_target[None])
            world.step(render=False)

    def link_T(name):
        t = np.asarray(art._physics_view.get_link_transforms())[0][bn.index(name)]
        return np.array(t[:3], float), quat_to_matrix((t[6], t[3], t[4], t[5]))

    # collision points of each hand link in its own link frame (from the live stage, so they match the physics)
    local = {}
    for ln in LINKS:
        lp = stage.GetPrimAtPath(f"/World/Robot/right_hand/{ln}")
        if not lp.IsValid():
            hits = [p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot"), Usd.TraverseInstanceProxies()) if p.GetName() == ln]
            lp = hits[0] if hits else lp
        inv = UsdGeom.Xformable(lp).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
        pts = []
        for p in Usd.PrimRange(lp, Usd.TraverseInstanceProxies()):
            if not p.HasAPI(UsdPhysics.CollisionAPI):
                continue
            m = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * inv
            if p.IsA(UsdGeom.Mesh):
                raw = list(UsdGeom.Mesh(p).GetPointsAttr().Get())
                pts.append(np.array([list(m.Transform(Gf.Vec3d(*map(float, v)))) for v in raw[::max(1, len(raw) // MAX_PTS)]]))
            elif p.IsA(UsdGeom.Cube):
                s = UsdGeom.Cube(p).GetSizeAttr().Get() / 2
                pts.append(np.array([list(m.Transform(Gf.Vec3d(a * s, b * s, c * s))) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]))
        if not pts:
            raise RuntimeError(f"no collision geometry under {ln}")
        local[ln] = np.vstack(pts)

    out = {"frame": "right_wrist_yaw_link", "grip_q": GRIP_Q, "closures": {}, "asset": str(G1_29DOF_USD)}
    for c in CLOSURES:
        for j, v in GRIP_Q.items():
            q_target[ia[f"right_hand_{j}_joint"]] = c * v
        step(int(1.0 * PHYSICS_HZ))
        pw, Rw = link_T("right_wrist_yaw_link")
        q = art.get_joint_positions()[0]
        per = {}
        for ln, P in local.items():
            pl, Rl = link_T(ln)
            per[ln.replace("right_hand_", "").replace("_link", "")] = (Rw.T @ ((Rl @ P.T).T + pl - pw).T).T.round(4).tolist()
        out["closures"][f"{c:.2f}"] = {"points": per, "q": {j: round(float(q[ia[f'right_hand_{j}_joint']]), 4) for j in GRIP_Q}}
        print("CLOSURE", c, {k: len(v) for k, v in per.items()}, flush=True)
    return out


FAILED = False
try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r))
    print("HULL_DONE", args.out, flush=True)
except Exception:
    print("HULL_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
