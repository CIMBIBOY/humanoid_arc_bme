"""DoorOpen prototype, step 1 (physics only, no sensors): the real SONIC deploy holds the G1 at a door's approach spot and the right hand is
brought to the door handle by a closed-loop reach, then closed on it.

    python.sh scripts/isaac/door_reach.py --scene <scene dir> --door obj_001 --deploy-dir <gear_sonic_deploy> --deploy-ld <LD> --out result.json

SONIC tracks arm targets loosely (0.15-0.25 rad), the handle bar is 12 mm thick: so the commanded wrist target is corrected by the integral of the
error between the handle and the wrist position computed (forward kinematics) from the MEASURED arm joints. Nothing of the simulation's truth is
used for the correction except the handle position (the scene's affordance; the robot's camera would give it on the real robot) and the pelvis pose.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--door", default="obj_001")
ap.add_argument("--grasp", default="grasp_0")
ap.add_argument("--stand-back", type=float, default=0.50, help="pelvis distance from the handle, along the approach axis (m)")
ap.add_argument("--tilt-deg", type=float, default=45.0, help="hand approach axis, degrees below horizontal (straight down is out of reach at this handle height)")
ap.add_argument("--palm-standoff", type=float, default=0.03, help="grasp point: this far back along the approach axis from the handle (m)")
ap.add_argument("--pull-speed", type=float, default=0.0, help="after closing the hand, walk backward at this speed (m/s) for 12 s and log the door angle")
ap.add_argument("--fk-bias", default="0.004,0.0,-0.044", help="calibration: true tool point minus forward-kinematics tool point in the pelvis frame (m); measured in the simulator, constant over the arm's range")
ap.add_argument("--contact-recoil-cm", type=float, default=2.5, help="contact = the pelvis has been pushed back this far (cm) from where the reach started; the reach stops there and the hand closes")
ap.add_argument("--pull-arc", action="store_true", help="pull along the door's arc (walking direction and turn follow the door angle) instead of straight back")
ap.add_argument("--pull-seconds", type=float, default=12.0)
ap.add_argument("--pull-arm-deg-s", type=float, default=0.0, help="pull with the ARM only: the hand follows the door's arc at this angular rate (deg/s), the body stands still")
ap.add_argument("--pull-arm-max-deg", type=float, default=40.0)
ap.add_argument("--deploy-dir", required=True)
ap.add_argument("--deploy-ld", default=os.environ.get("LD_LIBRARY_PATH", ""))
ap.add_argument("--bar-vertical", action="store_true", help="the handle bar is vertical (what the door asset actually has: 12 cm tall along z), not along the scene file's grasp-frame y axis (world x)")
ap.add_argument("--curl-z", action="store_true", help="hand frame with the bar along the WRIST Z axis (the fingers curl in the wrist x-y plane, index and middle sit at z = +-2.85 cm: URDF), approach = wrist x; the default puts the bar along wrist y")
ap.add_argument("--palm-lead", type=int, default=0, help="palm-first grasp (the Dex3 palm faces wrist +y and the fingers curl toward +y): wrist y = approach, wrist z = +-bar axis (1 = +, -1 = -), wrist x = y x z; with --bar-vertical and --tilt-deg 0 the bar lands in the pocket between palm and fingers when --palm-standoff is about 0.02")
ap.add_argument("--out", required=True)
ap.add_argument("--record", default="", help="save the robot pose, all joints and the door angle at 20 Hz to this .npy (for the third-person replay, render_replay.py)")
args, _ = ap.parse_known_args()

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("door_reach", lidar=False)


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

    bench = Bench(args.scene, "/tmp/door_reach_run", realtime=True, controller="sonic", role="physics", deploy_dir=args.deploy_dir,
                  deploy_ld=args.deploy_ld, defer_boot=True)
    sim, robot, deploy = bench.sim, bench.robot, bench.deploy
    obj = bench._door_objects()[args.door]
    aff = next(a for a in obj["affordances"] if a["name"] == args.grasp)
    zone = next(z for z in obj["approach_zones"] if z["affordance"] == args.grasp)
    handle = np.array(aff["pose_world"][:3], float)
    yaw = float(zone["facing_yaw"])
    face = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    start = handle - face * args.stand_back
    start[2] = 0.0
    res = {"door": args.door, "grasp": args.grasp, "handle_world": handle.tolist(), "stand_xy": start[:2].tolist(), "yaw": yaw, "log": []}

    bench.apply_door(args.door, 0.0)                                         # closed
    art = robot.art
    art.set_world_poses(np.array([[start[0], start[1], g1_model.ROOT_HEIGHT]]), np.array([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]]))
    art.set_velocities(np.zeros((1, 6)))
    bench.boot_info = deploy.boot()
    res["boot"] = bench.boot_info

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

    def tick(n_s: float, cmd=(0.0, 0.0, 0.0)):
        for _ in range(round(n_s / dt)):
            ctrl.step(sim.t, dt, measured(), cmd)
            sim.advance(dt)

    def pelvis():
        p, qt = art.get_world_poses()
        return np.asarray(p[0], float), quat_to_matrix(tuple(np.asarray(qt[0], float)))

    BIAS = np.array([float(v) for v in args.fk_bias.split(",")])
    kin_cache = {}

    def kin_for(waist):
        key = tuple(round(float(w), 3) for w in waist)
        if key not in kin_cache:
            try:
                kin_cache[key] = G1ArmKinematics("right", waist=key)
            except ValueError:                                              # the waist is outside the safe range (a stumble): keep the last model
                return kin_cache[next(reversed(kin_cache))] if kin_cache else G1ArmKinematics("right")
        return kin_cache[key]

    kin = G1ArmKinematics("right")
    hand = Dex3Hand("right")
    ctrl.on_arm(sim.t, None)
    tick(4.0)                                                                # stand, let it settle
    pp, rot = pelvis()
    res["pelvis_z"], res["tilt_deg"] = float(pp[2]), robot.truth()["tilt_deg"]
    st = measured()
    jp = dict(zip(st.joint_names, st.joint_pos))
    q_arm = np.array([jp[n] for n in UPPER_BODY_JOINTS[10:17]])
    hold = {n: jp[n] for n in UPPER_BODY_JOINTS}                              # waist and left arm stay where they are
    left_hand = [jp[n] for n in LEFT_HAND_JOINTS]
    tool0 = kin.fk(q_arm).position
    res["tool0_pelvis"] = [round(float(v), 3) for v in tool0]

    def world_to_pelvis(p_w):
        pp_, r_ = pelvis()
        return r_.T @ (np.asarray(p_w) - pp_)

    h_p = world_to_pelvis(handle)
    res["handle_pelvis"] = [round(float(v), 3) for v in h_p]
    R_aff0 = quat_to_matrix(tuple(aff["pose_world"][3:7]))                 # the scene's grasp frame (w, x, y, z): x = approach (straight down), y = the bar
    a_ = math.radians(args.tilt_deg)
    ax_w = math.cos(a_) * face - math.sin(a_) * np.array([0.0, 0.0, 1.0])  # reachable approach: tilted from the door side, from above
    bar_src = np.array([0.0, 0.0, 1.0]) if args.bar_vertical else R_aff0[:, 1]
    bar_w = bar_src - (bar_src @ ax_w) * ax_w
    bar_w /= np.linalg.norm(bar_w)
    if args.palm_lead:
        bz = bar_w * float(np.sign(args.palm_lead))
        R_aff = np.stack([np.cross(ax_w, bz), ax_w, bz], 1)
    elif args.curl_z:
        R_aff = np.stack([ax_w, np.cross(bar_w, ax_w), bar_w], 1)
    else:
        R_aff = np.stack([ax_w, bar_w, np.cross(ax_w, bar_w)], 1)
    handle0 = handle.copy()                                                  # the handle itself (world), before the palm standoff
    handle = handle - ax_w * args.palm_standoff                            # where the palm point goes
    res["approach_axis_world"] = [round(float(v), 2) for v in R_aff[:, 0]]
    pre_w = handle - R_aff[:, 0] * 0.12                                      # back along the approach axis
    pre_p = world_to_pelvis(pre_w)
    # orientation: keep the one the arm has now (position-only task; ori_weight small)
    from humanoid_arc_bme.onboard.manipulation.kinematics import _matrix_to_quat
    corr = np.zeros(3)
    set_p = np.array(tool0, float)
    closure = 0.0

    ik_ok = [True]

    def command():
        nonlocal q_arm
        pp_, r_ = pelvis()
        quat_p = tuple(_matrix_to_quat(r_.T @ R_aff))                       # the grasp orientation in the pelvis frame, from the pelvis pose now
        r = kin.ik(Pose(tuple(set_p + corr), quat_p), q_arm, ori_weight=0.5, max_iters=80)
        ik_ok[0] = bool(r.pos_err_m < 0.02)
        body = [hold[n] for n in UPPER_BODY_JOINTS]
        for i, v in enumerate(r.q):
            body[10 + i] = float(v)
        ctrl.set_upper_body(body, left_hand, list(hand.closure_to_joints(closure)))
        return r

    widx = list(art.body_names).index("right_wrist_yaw_link")

    def truth_tool_world():
        tr = np.asarray(art._physics_view.get_link_transforms())[0][widx]
        r = quat_to_matrix((tr[6], tr[3], tr[4], tr[5]))
        return tr[:3] + r @ np.array(kin.tool_offset)

    def measured_fk_tool():
        jm_ = dict(zip(measured().joint_names, measured().joint_pos))
        return kin_for([jm_[n] for n in UPPER_BODY_JOINTS[0:3]]).fk(np.array([jm_[n] for n in UPPER_BODY_JOINTS[10:17]])).position

    def run_phase(tag, goal_w, seconds, speed=0.08, integrate=True, walk=(0.0, 0.0, 0.0)):
        nonlocal set_p, corr, q_arm, kin
        t_end = sim.t + seconds
        base_fwd = float((pelvis()[0] - start) @ face)
        while sim.t < t_end:
            stm = measured()
            jm = dict(zip(stm.joint_names, stm.joint_pos))
            q_arm = np.array([jm[n] for n in UPPER_BODY_JOINTS[10:17]])
            kin = kin_for([jm[n] for n in UPPER_BODY_JOINTS[0:3]])
            meas_p = np.array(kin.fk(q_arm).position)
            d = (world_to_pelvis(goal_w) - BIAS) - set_p                       # the goal in the kinematic model's frame
            n_ = np.linalg.norm(d)
            if n_ > 1e-4:
                set_p = set_p + d / n_ * min(speed * dt, n_)
            if integrate:
                err = set_p - meas_p
                if ik_ok[0]:                                                       # no windup while the IK cannot reach the setpoint
                    corr = np.clip(corr + 0.8 * err * dt, -0.10, 0.10)
            ik = command()
            ctrl.step(sim.t, dt, stm, walk() if callable(walk) else walk)
            sim.advance(dt)
            if tag == "reach" and base_fwd - float((pelvis()[0] - start) @ face) > args.contact_recoil_cm / 100.0:
                res["contact_at_t"] = round(sim.t, 2)
                return True                                              # contact: stop pushing
            if int(round(sim.t / dt)) % 10 == 0:
                pp_, r_ = pelvis()
                tool_w = pp_ + r_ @ (meas_p + BIAS)
                res["log"].append({"phase": tag, "t": round(sim.t, 2), "tool_to_handle_cm": round(float(np.linalg.norm(tool_w - handle)) * 100, 1),
                                   "door_deg": round(math.degrees(float(np.asarray(bench._doors[args.door].get_joint_positions())[0][0])), 1),
                                   "fk_resid_pelvis_cm": [round(float(v) * 100, 1) for v in (pelvis()[1].T @ (truth_tool_world() - pelvis()[0]) - meas_p)],
                                   "TRUE_tool_to_handle_cm": round(float(np.linalg.norm(truth_tool_world() - handle)) * 100, 1),
                                   "ik_err_cm": round(ik.pos_err_m * 100, 1), "ik_conv": bool(ik.converged), "q_cmd_minus_meas": [round(float(v), 2) for v in (ik.q - q_arm)],
                                   "set_minus_goal_cm": round(float(np.linalg.norm(set_p - world_to_pelvis(goal_w))) * 100, 1), "waist_deg": [round(math.degrees(jm[n]), 1) for n in UPPER_BODY_JOINTS[0:3]], "fk_vs_true_cm": round(float(np.linalg.norm(truth_tool_world() - tool_w)) * 100, 1),
                                   "meas_vs_set_cm": round(float(np.linalg.norm(set_p - meas_p)) * 100, 1), "corr_cm": [round(float(c) * 100, 1) for c in corr],
                                   "tilt": round(robot.truth()["tilt_deg"], 1), "pelvis_xy_from_start_cm": [round(float(v) * 100, 1) for v in (pelvis()[0][:2] - start[:2])], "hand_closure": round(hand.joints_to_closure([jm[n] for n in RIGHT_HAND_JOINTS]), 2)})

    rec = []
    if args.record:
        def _rec(_s):
            pz, qz = art.get_world_poses()
            rec.append(np.concatenate([[sim.t], np.asarray(pz[0], float), np.asarray(qz[0], float), np.asarray(art.get_joint_positions()[0], float),
                                       [float(np.asarray(bench._doors[args.door].get_joint_positions())[0][0])]]))
        sim.every(0.05, _rec)
    run_phase("pregrasp", pre_w, 14.0)
    contact = run_phase("reach", handle, 8.0, speed=0.04)
    res["contact"] = bool(contact)
    if contact:
        set_p = np.array(measured_fk_tool(), float)                          # hold where the hand is: no more pushing
    stm = measured(); jm = dict(zip(stm.joint_names, stm.joint_pos))
    q_arm = np.array([jm[n] for n in UPPER_BODY_JOINTS[10:17]])
    pp_, r_ = pelvis()
    res["final_tool_to_handle_cm"] = round(float(np.linalg.norm(pp_ + r_ @ (np.array(kin.fk(q_arm).position) + BIAS) - handle)) * 100, 1)
    res["final_TRUE_tool_to_handle_cm"] = round(float(np.linalg.norm(truth_tool_world() - handle)) * 100, 1)
    closure = 1.0
    run_phase("close", handle, 4.0, speed=0.0)
    # where the real finger links and the bar are, in the wrist frame, at the end of the close (the check the reviewer asked for)
    trs = np.asarray(art._physics_view.get_link_transforms())[0]
    rw = quat_to_matrix((trs[widx][6], trs[widx][3], trs[widx][4], trs[widx][5]))
    in_wrist = lambda pw: [round(float(v), 4) for v in rw.T @ (np.asarray(pw) - trs[widx][:3])]      # noqa: E731
    res["wrist_frame"] = {
        "bar_centre": in_wrist(handle0), "bar_axis": [round(float(v), 3) for v in rw.T @ (np.array([0.0, 0.0, 1.0]) if args.bar_vertical else bar_w)],
        "bodies": {n: in_wrist(trs[i][:3]) for i, n in enumerate(art.body_names) if n.startswith("right_hand") or n.startswith("right_wrist")}}
    if args.pull_arm_deg_s:
        lever = float(aff.get("lever_arm", 0.76))
        hinge_dir = 1.0 if float(obj["pose"][0]) > handle0[0] else -1.0
        hinge_w = handle0[:2] + np.array([hinge_dir * lever, 0.0])
        h_rel0 = handle0[:2] - hinge_w
        sense = 1.0
        th_t = 0.0
        while th_t < math.radians(args.pull_arm_max_deg):
            th_t += math.radians(args.pull_arm_deg_s) * 0.5
            rotm = np.array([[math.cos(sense * th_t), -math.sin(sense * th_t)], [math.sin(sense * th_t), math.cos(sense * th_t)]])
            goal_w = np.append(hinge_w + rotm @ h_rel0, handle0[2]) - np.append(rotm @ ax_w[:2], ax_w[2]) * args.palm_standoff
            run_phase("pull", goal_w, 0.5, speed=0.15, integrate=True)
    if args.pull_speed:
        if args.pull_arc:
            lever = float(aff.get("lever_arm", 0.76))
            center_x = float(obj["pose"][0])
            hinge_dir = 1.0 if center_x > handle0[0] else -1.0               # the hinge is on the far side of the door's centre from the handle
            hinge_w = handle0[:2] + np.array([hinge_dir * lever, 0.0])
            h_rel0 = handle0[:2] - hinge_w
            sense = 1.0 if (np.cross(np.append(h_rel0, 0.0), np.array([0.0, -1.0, 0.0]))[2] * 1.0) > 0 else -1.0   # door swings toward the robot (-face): +1 = counter-clockwise
            res["arc"] = {"hinge_world": hinge_w.tolist(), "lever": lever, "sense": sense}

            gate = {}

            def arc_cmd():
                th = float(np.asarray(bench._doors[args.door].get_joint_positions())[0][0])
                th = abs(th)
                rot = sense * th
                h_rel = np.array([[math.cos(rot), -math.sin(rot)], [math.sin(rot), math.cos(rot)]]) @ h_rel0
                tang = sense * np.array([-h_rel[1], h_rel[0]]) / np.linalg.norm(h_rel)   # direction of the handle's motion, world
                psi = math.atan2(pelvis()[1][1, 0], pelvis()[1][0, 0])
                # gate on the hand: pull only while the hand (from the measured joints) is on the handle's current position; stop when it slips
                rotm = np.array([[math.cos(rot), -math.sin(rot)], [math.sin(rot), math.cos(rot)]])
                h_now = np.append(hinge_w + rotm @ h_rel0, handle0[2]) - np.append(rotm @ ax_w[:2], ax_w[2]) * args.palm_standoff
                pp_, r_ = pelvis()
                hand_w = pp_ + r_ @ (np.array(measured_fk_tool()) + BIAS)
                err = float(np.linalg.norm(hand_w - h_now))
                gate["err"] = err
                v = args.pull_speed * float(np.clip((0.08 - err) / 0.05, 0.0, 1.0))
                vb = np.array([[math.cos(psi), math.sin(psi)], [-math.sin(psi), math.cos(psi)]]) @ (tang * v)
                return (float(vb[0]), float(vb[1]), float(sense * v / lever))
            run_phase("pull", handle, args.pull_seconds, speed=0.0, integrate=False, walk=arc_cmd)
        else:
            run_phase("pull", handle, args.pull_seconds, speed=0.0, integrate=False, walk=(-abs(args.pull_speed), 0.0, 0.0))
    res["final_door_deg"] = round(math.degrees(float(np.asarray(bench._doors[args.door].get_joint_positions())[0][0])), 1)
    if args.record:
        np.save(args.record, np.array(rec))
    jm = dict(zip(measured().joint_names, measured().joint_pos))
    qh = [jm[n] for n in RIGHT_HAND_JOINTS]
    gs = hand.grasp_state(qh, 1.0)
    res["grasp_state"] = {k: (v if not isinstance(v, (np.floating, np.bool_)) else v.item()) for k, v in gs.__dict__.items()} if hasattr(gs, "__dict__") else str(gs)
    res["hand_closure_measured"] = round(hand.joints_to_closure(qh), 3)
    res["final_tilt_deg"] = robot.truth()["tilt_deg"]
    res["fallen"] = robot.truth()["fallen"]
    return res


FAILED = False
try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, indent=1, default=str))
    print("DOOR_REACH_DONE", json.dumps({k: v for k, v in r.items() if k != "log"}, default=str), flush=True)
except Exception:
    print("DOOR_REACH_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
