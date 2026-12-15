"""DoorOpen option A (physics only, no sensors): push a door open with the flat right hand while walking forward, real SONIC deploy.

    python.sh scripts/isaac/door_push.py --scene <scene dir> --door obj_001 --deploy-dir <gear_sonic_deploy> --deploy-ld <LD> --out result.json

1. Measures which way the panel swings for a positive hinge angle (kinematically, then closes it again).
2. Stands the robot at the door's approach spot, holds the hand flat in front of the chest (IK, position + orientation, closed-loop on the measured
   arm joints as in door_reach.py), walks forward at --speed while the hand stays put in the body frame, and logs the door angle.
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
ap.add_argument("--scene", required=True)
ap.add_argument("--door", default="obj_001")
ap.add_argument("--grasp", default="grasp_0")
ap.add_argument("--stand-back", type=float, default=0.55)
ap.add_argument("--hand-x", type=float, default=0.38, help="palm point ahead of the pelvis (m)")
ap.add_argument("--hand-y", type=float, default=-0.10, help="palm point left of the pelvis (m)")
ap.add_argument("--hand-z", type=float, default=0.20, help="palm point above the pelvis (m)")
ap.add_argument("--speed", type=float, default=0.15)
ap.add_argument("--seconds", type=float, default=40.0)
ap.add_argument("--deploy-dir", required=True)
ap.add_argument("--deploy-ld", default=os.environ.get("LD_LIBRARY_PATH", ""))
ap.add_argument("--out", required=True)
ap.add_argument("--record", default="", help="save pose, joints and door angle at 20 Hz to this .npy (render_replay.py)")
args, _ = ap.parse_known_args()

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("door_push", lidar=False)


def main() -> dict:
    from types import SimpleNamespace

    import numpy as np

    from humanoid_arc_bme.isaac import g1_model
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.isaac.sonic import sonic_planner_controller_class
    from humanoid_arc_bme.onboard.api.safety import load_limits
    from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, MOTOR_JOINTS, RIGHT_HAND_JOINTS, UPPER_BODY_JOINTS
    from humanoid_arc_bme.onboard.geometry import quat_to_matrix
    from humanoid_arc_bme.onboard.manipulation.dex3 import Dex3Hand
    from humanoid_arc_bme.onboard.manipulation.kinematics import G1ArmKinematics
    from humanoid_arc_bme.onboard.paths import DEFAULT_LIMITS
    from humanoid_arc_bme.onboard.pipeline.interfaces import Pose

    bench = Bench(args.scene, "/tmp/door_push_run", realtime=True, controller="sonic", role="physics", deploy_dir=args.deploy_dir,
                  deploy_ld=args.deploy_ld, defer_boot=True)
    sim, robot, deploy = bench.sim, bench.robot, bench.deploy
    obj = bench._door_objects()[args.door]
    aff = next(a for a in obj["affordances"] if a["name"] == args.grasp)
    zone = next(z for z in obj["approach_zones"] if z["affordance"] == args.grasp)
    handle = np.array(aff["pose_world"][:3], float)
    yaw = float(zone["facing_yaw"])
    face = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    res = {"door": args.door, "handle_world": handle.tolist(), "yaw": yaw, "log": []}

    # 1. which way does the panel swing?
    bench.apply_door(args.door, 0.0)
    darts = bench._doors[args.door]
    pidx = list(darts.body_names).index("panel")

    def panel_pos():
        return np.asarray(darts._physics_view.get_link_transforms())[0][pidx][:3]

    def door_angle():
        return float(np.asarray(darts.get_joint_positions())[0][0])

    sim.advance(0.2)
    p0 = panel_pos().copy()
    bench.apply_door(args.door, 0.9)
    sim.advance(0.2)
    p1 = panel_pos().copy()
    bench.apply_door(args.door, -0.9)
    sim.advance(0.2)
    p2 = panel_pos().copy()
    bench.apply_door(args.door, 0.0)
    sim.advance(0.2)
    along = lambda p: float((p - p0) @ face)                                 # noqa: E731 - movement along the robot's walking direction
    res["panel_shift_along_walk_dir"] = {"+0.9rad": round(along(p1), 3), "-0.9rad": round(along(p2), 3)}
    res["swings_away_for"] = "+" if along(p1) > along(p2) else "-"
    res["door_limits_deg"] = [round(math.degrees(v), 1) for v in bench.view_limits(args.door)] if hasattr(bench, "view_limits") else None

    start = handle - face * args.stand_back
    start[2] = 0.0
    art = robot.art
    art.set_world_poses(np.array([[start[0], start[1], g1_model.ROOT_HEIGHT]]), np.array([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]]))
    art.set_velocities(np.zeros((1, 6)))
    res["boot"] = deploy.boot()
    limits = load_limits(DEFAULT_LIMITS)
    names = MOTOR_JOINTS + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS

    def measured():
        q = art.get_joint_positions()[0]
        pos = np.concatenate([q[robot.i_motor], q[robot.i_hand[0]], q[robot.i_hand[1]]])
        return SimpleNamespace(joint_names=names, joint_pos=tuple(map(float, pos)))

    class Tx:
        def send(self, msg):
            deploy.on_message(msg, sim.t)

        def close(self):
            pass

    ctrl = sonic_planner_controller_class()(Tx(), enabled=True, threaded=False, clock=lambda: sim.t, limits=limits, start_control=True)
    dt = 0.05
    ctrl.on_arm(sim.t, None)
    for _ in range(round(4.0 / dt)):
        ctrl.step(sim.t, dt, measured(), (0, 0, 0))
        sim.advance(dt)
    jp = dict(zip(*[measured().joint_names, measured().joint_pos]))
    hold = {n: jp[n] for n in UPPER_BODY_JOINTS}
    left_hand = [jp[n] for n in LEFT_HAND_JOINTS]
    hand = Dex3Hand("right")
    q_arm = np.array([jp[n] for n in UPPER_BODY_JOINTS[10:17]])
    kin_cache = {}

    def kin_for(waist):
        key = tuple(round(float(w), 3) for w in waist)
        if key not in kin_cache:
            kin_cache[key] = G1ArmKinematics("right", waist=key)
        return kin_cache[key]

    goal_p = np.array([args.hand_x, args.hand_y, args.hand_z])
    set_p = np.array(kin_for(hold[n] for n in UPPER_BODY_JOINTS[0:3]).fk(q_arm).position, float) if False else np.array(G1ArmKinematics("right").fk(q_arm).position, float)
    corr = np.zeros(3)
    quat_flat = (1.0, 0.0, 0.0, 0.0)                                         # hand axes = pelvis axes: fingers forward
    pushed = [0.0]
    rec = []
    if args.record:
        def _rec(_s):
            pz, qz = art.get_world_poses()
            rec.append(np.concatenate([[sim.t], np.asarray(pz[0], float), np.asarray(qz[0], float), np.asarray(art.get_joint_positions()[0], float), [door_angle()]]))
        sim.every(0.05, _rec)
    t_end = sim.t + args.seconds
    walking = [False]
    t_walk = None
    while sim.t < t_end:
        stm = measured()
        jm = dict(zip(stm.joint_names, stm.joint_pos))
        q_arm = np.array([jm[n] for n in UPPER_BODY_JOINTS[10:17]])
        kin = kin_for([jm[n] for n in UPPER_BODY_JOINTS[0:3]])
        meas_p = np.array(kin.fk(q_arm).position)
        d = goal_p - set_p
        n_ = np.linalg.norm(d)
        if n_ > 1e-4:
            set_p = set_p + d / n_ * min(0.08 * dt, n_)
        err = set_p - meas_p
        r = kin.ik(Pose(tuple(set_p + corr), quat_flat), q_arm, ori_weight=0.5, max_iters=80)
        if r.pos_err_m < 0.02:
            corr = np.clip(corr + 0.8 * err * dt, -0.10, 0.10)
        body = [hold[n] for n in UPPER_BODY_JOINTS]
        for i, v in enumerate(r.q):
            body[10 + i] = float(v)
        ctrl.set_upper_body(body, left_hand, list(hand.closure_to_joints(0.0)))
        if not walking[0] and n_ < 2e-3 and sim.t > 4.0 + 14.0:             # the hand is in place: start walking
            walking[0], t_walk = True, sim.t
        ctrl.step(sim.t, dt, stm, (args.speed, 0.0, 0.0) if walking[0] else (0.0, 0.0, 0.0))
        sim.advance(dt)
        if int(round(sim.t / dt)) % 10 == 0:
            tr = robot.truth()
            res["log"].append({"t": round(sim.t, 1), "walking": walking[0], "door_deg": round(math.degrees(door_angle()), 1),
                               "robot_fwd_m": round(float((np.array(tr["pos"]) - start) @ face), 2), "robot_lat_m": round(float((np.array(tr["pos"]) - start) @ np.array([-face[1], face[0], 0])), 2),
                               "tilt": round(tr["tilt_deg"], 1), "ik_err_cm": round(r.pos_err_m * 100, 1), "meas_vs_set_cm": round(float(np.linalg.norm(set_p - meas_p)) * 100, 1)})
            if math.degrees(abs(door_angle())) > 85 and walking[0] and (np.array(tr["pos"]) - start) @ face > args.stand_back + 0.9:
                break
    res["final_door_deg"] = round(math.degrees(door_angle()), 1)
    if args.record:
        np.save(args.record, np.array(rec))
    tr = robot.truth()
    res["final_robot_fwd_m"] = round(float((np.array(tr["pos"]) - start) @ face), 2)
    res["fallen"] = tr["fallen"]
    return res


FAILED = False
try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, indent=1, default=str))
    print("DOOR_PUSH_DONE", json.dumps({k: v for k, v in r.items() if k != "log"}, default=str), flush=True)
except Exception:
    print("DOOR_PUSH_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
