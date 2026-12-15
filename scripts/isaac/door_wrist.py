"""DoorOpen via SONIC's task-space wrist input (planner field vr_position / vr_orientation), physics only.

Stands the robot BESIDE the door's swing (not in front of it), hooks the handle with a closed-loop wrist target (the true wrist-link pose is the
measurement here: a calibration experiment), cracks the door open to --crack-deg by moving the hand along the door's arc, releases, retracts.
    python.sh scripts/isaac/door_wrist.py --scene <dir> --deploy-dir <d> --deploy-ld <ld> --out result.json
"""
from __future__ import annotations

import argparse, json, math, os, sys, traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--door", default="obj_001")
ap.add_argument("--grasp", default="grasp_0")
ap.add_argument("--stance", default="-0.40,-0.25", help="pelvis position relative to the handle in the world (x, y), m: beside the swing")
ap.add_argument("--tilt-deg", type=float, default=60.0)
ap.add_argument("--standoff", type=float, default=0.06)
ap.add_argument("--crack-deg", type=float, default=18.0)
ap.add_argument("--crack-rate-deg-s", type=float, default=4.0)
ap.add_argument("--corr-clamp", type=float, default=0.30)
ap.add_argument("--flip-roll", type=int, default=0, help="rotate the hand frame 180 deg about its approach axis (sign convention of the bar axis)")
ap.add_argument("--deploy-dir", required=True)
ap.add_argument("--deploy-ld", default=os.environ.get("LD_LIBRARY_PATH", ""))
ap.add_argument("--out", required=True)
args, _ = ap.parse_known_args()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("door_wrist", lidar=False)


def main() -> dict:
    from types import SimpleNamespace
    import numpy as np
    from humanoid_arc_bme.isaac import g1_model
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.isaac.sonic import sonic_planner_controller_class
    from humanoid_arc_bme.onboard.api.safety import load_limits
    from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, MOTOR_JOINTS, RIGHT_HAND_JOINTS
    from humanoid_arc_bme.onboard.geometry import quat_to_matrix
    from humanoid_arc_bme.onboard.manipulation.dex3 import Dex3Hand
    from humanoid_arc_bme.onboard.manipulation.kinematics import _matrix_to_quat
    from humanoid_arc_bme.onboard.paths import DEFAULT_LIMITS

    bench = Bench(args.scene, "/tmp/door_wrist_run", realtime=True, controller="sonic", role="physics", deploy_dir=args.deploy_dir,
                  deploy_ld=args.deploy_ld, defer_boot=True)
    sim, robot, deploy = bench.sim, bench.robot, bench.deploy
    obj = bench._door_objects()[args.door]
    aff = next(a for a in obj["affordances"] if a["name"] == args.grasp)
    handle0 = np.array(aff["pose_world"][:3], float)
    lever = float(aff.get("lever_arm", 0.76))
    hinge_dir = 1.0 if float(obj["pose"][0]) > handle0[0] else -1.0
    hinge_w = handle0[:2] + np.array([hinge_dir * lever, 0.0])
    h_rel0 = handle0[:2] - hinge_w
    sx, sy = (float(v) for v in args.stance.split(","))
    start = np.array([handle0[0] + sx, handle0[1] + sy, 0.0])
    yaw = math.atan2(handle0[1] - start[1], handle0[0] - start[0])
    res = {"door": args.door, "stance_world": start[:2].tolist(), "yaw_deg": round(math.degrees(yaw), 1), "hinge_world": hinge_w.tolist(), "log": []}
    res["stance_to_hinge_m"] = round(float(np.linalg.norm(start[:2] - hinge_w)), 2)

    bench.apply_door(args.door, 0.0)
    darts = bench._doors[args.door]
    art = robot.art
    art.set_world_poses(np.array([[start[0], start[1], g1_model.ROOT_HEIGHT]]), np.array([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]]))
    art.set_velocities(np.zeros((1, 6)))
    res["boot"] = deploy.boot()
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

    base = sonic_planner_controller_class()

    class Ctl(base):
        vr = None
        vro = None
        rh = None
        lh = None
        def _optional(self):
            out = {}
            if self.vr is not None:
                out["vr_position"] = self.vr
            if self.vro is not None:
                out["vr_orientation"] = self.vro
            if self.rh is not None:
                out["right_hand_joints"] = self.rh
                out["left_hand_joints"] = self.lh
            return out

    ctrl = Ctl(Tx(), enabled=True, threaded=False, clock=lambda: sim.t, limits=load_limits(DEFAULT_LIMITS), start_control=True)
    idx = {n: list(art.body_names).index(n) for n in ("left_wrist_yaw_link", "right_wrist_yaw_link", "torso_link")}
    hand = Dex3Hand("right")
    dt = 0.05

    def pelvis():
        p, q = art.get_world_poses()
        return np.asarray(p[0], float), quat_to_matrix(tuple(np.asarray(q[0], float)))

    def link(n):
        tr = np.asarray(art._physics_view.get_link_transforms())[0][idx[n]]
        pp, r = pelvis()
        return r.T @ (tr[:3] - pp), r.T @ quat_to_matrix((tr[6], tr[3], tr[4], tr[5]))

    def door_deg():
        return math.degrees(float(np.asarray(darts.get_joint_positions())[0][0]))

    def tick(cmd=(0.0, 0.0, 0.0)):
        ctrl.step(sim.t, dt, measured(), cmd)
        sim.advance(dt)

    ctrl.on_arm(sim.t, None)
    for _ in range(round(5.0 / dt)):
        tick()
    nl, _ = link("left_wrist_yaw_link")
    nr, Rn = link("right_wrist_yaw_link")
    nt, _ = link("torso_link")
    res["neutral_right_wrist_pelvis"] = [round(float(v), 3) for v in nr]
    qn = lambda R: [float(v) for v in _matrix_to_quat(R)]                    # noqa: E731
    left_q, head_q = qn(link("left_wrist_yaw_link")[1]), qn(link("torso_link")[1])
    lhand = [float(v) for v in measured().joint_pos[-14:-7]]
    state = {"cmd_p": nr.copy(), "R": Rn.copy(), "closure": 0.0}
    ctrl.vr = [float(v) for v in np.concatenate([nl, nr, nt])]
    ctrl.vro = left_q + qn(Rn) + head_q
    ctrl.rh, ctrl.lh = [float(v) for v in hand.closure_to_joints(0.0)], lhand
    for _ in range(round(3.0 / dt)):
        tick()
    off = link("right_wrist_yaw_link")[0] - nr
    Rm0 = link("right_wrist_yaw_link")[1]
    C = Rn.T @ Rm0                                                           # achieved = commanded @ C: SONIC's wrist frame vs the link frame
    res["ori_offset_deg"] = round(math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(C) - 1) / 2)))), 1)
    res["offset_at_neutral_cm"] = [round(float(v) * 100, 1) for v in off]
    O = off.copy()                                                          # measured minus commanded (pelvis frame), refined by the loop
    corr = np.zeros(3)
    a_ = math.radians(args.tilt_deg)
    ax_w = math.cos(a_) * np.array([0.0, 1.0, 0.0]) - math.sin(a_) * np.array([0.0, 0.0, 1.0])
    bar_w = np.array([1.0, 0.0, 0.0]) - ax_w[0] * ax_w
    bar_w /= np.linalg.norm(bar_w)
    if args.flip_roll:
        bar_w = -bar_w
    R_aff = np.stack([ax_w, bar_w, np.cross(ax_w, bar_w)], 1)
    tool_off = 0.10
    Rc_state = {"Rc": None}

    def rotvec(R):
        c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
        a = math.acos(c)
        if a < 1e-6:
            return np.zeros(3)
        v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        if abs(math.sin(a)) < 1e-4:                                          # near 180 deg: axis from the symmetric part
            axis = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
            return a * axis / max(np.linalg.norm(axis), 1e-9)
        return a * v / (2 * math.sin(a))

    def expm_rot(w):
        a = float(np.linalg.norm(w))
        if a < 1e-9:
            return np.eye(3)
        k = w / a
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K

    def desired_wrist_pelvis(tool_w):
        pp, r = pelvis()
        Rt = r.T @ R_aff
        return r.T @ (tool_w - pp) - Rt[:, 0] * tool_off, Rt

    def drive(tool_w, seconds, tag, ki=1.2, closure=None, stop_on_err=None, ki_ori=1.5):
        """Command the wrist toward `tool_w` (world tool point) for `seconds`; closed loop on the measured wrist link."""
        nonlocal corr
        if closure is not None:
            state["closure"] = closure
            ctrl.rh = [float(v) for v in hand.closure_to_joints(closure)]
        for k in range(round(seconds / dt)):
            des, Rt = desired_wrist_pelvis(tool_w)
            meas, Rm = link("right_wrist_yaw_link")
            corr = np.clip(corr + ki * (des - meas) * dt, -args.corr_clamp, args.corr_clamp)
            cmd = des - O + corr
            ctrl.vr = [float(v) for v in np.concatenate([nl, cmd, nt])]
            if Rc_state["Rc"] is None:
                Rc_state["Rc"] = Rt.copy()
            w = rotvec(Rt @ Rm.T)                                            # rotation that takes the measured orientation to the wanted one
            nrm = float(np.linalg.norm(w))
            if nrm > 1.2:
                w = w * 1.2 / nrm                                            # at most ~70 deg per step of the integrator input: no flips
            Rc_state["Rc"] = expm_rot(ki_ori * dt * w) @ Rc_state["Rc"]
            ctrl.vro = left_q + qn(Rc_state["Rc"]) + head_q
            tick()
            err = float(np.linalg.norm(des - meas))
            if k % 10 == 0:
                pp, r = pelvis()
                tool_true = pp + r @ (meas + Rm[:, 0] * tool_off)
                ori_err = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Rt.T @ Rm) - 1) / 2))))
                res["log"].append({"tag": tag, "t": round(sim.t, 1), "wrist_err_cm": round(err * 100, 1), "ori_err_deg": round(ori_err, 1),
                                   "tool_to_target_cm": round(float(np.linalg.norm(tool_true - tool_w)) * 100, 1), "door_deg": round(door_deg(), 1),
                                   "corr_cm": [round(float(c) * 100, 1) for c in corr], "tilt": round(robot.truth()["tilt_deg"], 1),
                                   "pelvis_move_cm": round(float(np.linalg.norm((pelvis()[0] - start)[:2])) * 100, 1),
                                   "r_arm": [round(float(v), 2) for v in measured().joint_pos[-7:]], "waist": [round(float(v), 2) for v in measured().joint_pos[12:15]]})
            if stop_on_err is not None and k * dt > 1.5 and err > stop_on_err:
                return True
        return False

    hook = handle0 - ax_w * args.standoff
    pre = hook - ax_w * 0.12
    # glide from the neutral wrist to the pre-hook point, then in
    cur = pelvis()[0] + pelvis()[1] @ (nr + Rn[:, 0] * tool_off)
    for tag, goal, sec in (("pre", pre, 12.0), ("in", hook, 8.0)):
        for s in range(1, 9):
            tool_w = cur + (goal - cur) * s / 8.0
            if drive(tool_w, sec / 8.0, tag, stop_on_err=0.045 if tag == "in" else None):
                res["contact_at"] = round(sim.t, 1)
                break
        else:
            cur = goal
            continue
        break
    res["after_reach"] = res["log"][-1] if res["log"] else None
    drive(pelvis()[0] * 0 + (pelvis()[0] + pelvis()[1] @ (link("right_wrist_yaw_link")[0] + link("right_wrist_yaw_link")[1][:, 0] * tool_off)), 0.1, "hold")
    hold_pt = pelvis()[0] + pelvis()[1] @ (link("right_wrist_yaw_link")[0] + link("right_wrist_yaw_link")[1][:, 0] * tool_off)
    drive(hold_pt, 3.0, "close", closure=1.0)
    res["closure_measured"] = round(hand.joints_to_closure([measured().joint_pos[-7:][i] for i in range(7)]), 2)
    # crack the door open along its arc
    th = 0.0
    while th < math.radians(args.crack_deg):
        th += math.radians(args.crack_rate_deg_s) * 0.5
        rotm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        tool_w = np.append(hinge_w + rotm @ h_rel0, handle0[2]) - np.array([rotm @ ax_w[:2]][0].tolist() + [ax_w[2]]) * args.standoff
        drive(tool_w, 0.5, "crack", ki=1.5)
    res["door_deg_after_crack"] = round(door_deg(), 1)
    drive(tool_w, 2.0, "hold-open")
    res["door_deg_after_hold"] = round(door_deg(), 1)
    drive(tool_w, 1.5, "release", closure=0.0)
    res["door_deg_final"] = round(door_deg(), 1)
    res["fallen"] = robot.truth()["fallen"]
    return res


FAILED = False
try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, indent=1, default=str))
    print("DOOR_WRIST_DONE", json.dumps({k: v for k, v in r.items() if k != "log"}, default=str), flush=True)
except Exception:
    print("DOOR_WRIST_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
