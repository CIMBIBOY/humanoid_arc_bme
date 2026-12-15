"""ORIENTATION PROBE (derived from wrist_mode_test). SONIC task-space wrist input (planner field vr_position: left wrist, right wrist, torso, root frame) vs the joint-target input: how well does
the real wrist follow?  Physics only.  python.sh scripts/isaac/wrist_mode_test.py --scene <dir> --deploy-dir <d> --deploy-ld <ld> --out result.json"""
from __future__ import annotations

import argparse, json, math, os, sys, traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--delta", default="0.12,0.0,0.10", help="right wrist target change from the neutral position (m, pelvis frame)")
ap.add_argument("--walk", type=float, default=0.0, help="also walk forward at this command while holding the target")
ap.add_argument("--deploy-dir", required=True)
ap.add_argument("--deploy-ld", default=os.environ.get("LD_LIBRARY_PATH", ""))
ap.add_argument("--out", required=True)
args, _ = ap.parse_known_args()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("wrist_mode_test", lidar=False)


def main() -> dict:
    from types import SimpleNamespace
    import numpy as np
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.isaac.sonic import sonic_planner_controller_class
    from humanoid_arc_bme.onboard.api.safety import load_limits
    from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, MOTOR_JOINTS, RIGHT_HAND_JOINTS
    from humanoid_arc_bme.onboard.geometry import quat_to_matrix
    from humanoid_arc_bme.onboard.paths import DEFAULT_LIMITS
    from humanoid_arc_bme.onboard.manipulation.kinematics import _matrix_to_quat

    bench = Bench(args.scene, "/tmp/wrist_run", realtime=True, controller="sonic", role="physics", deploy_dir=args.deploy_dir, deploy_ld=args.deploy_ld, defer_boot=True)
    sim, robot, deploy = bench.sim, bench.robot, bench.deploy
    res = {"log": []}
    res["boot"] = deploy.boot()
    art = robot.art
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
        def _optional(self):
            out = {} if self.vr is None else {"vr_position": self.vr}
            if self.vro is not None:
                out["vr_orientation"] = self.vro
            return out

    ctrl = Ctl(Tx(), enabled=True, threaded=False, clock=lambda: sim.t, limits=load_limits(DEFAULT_LIMITS), start_control=True)
    idx = {n: list(art.body_names).index(n) for n in ("left_wrist_yaw_link", "right_wrist_yaw_link", "torso_link")}

    def link_pelvis(n):
        tr = np.asarray(art._physics_view.get_link_transforms())[0][idx[n]]
        pp, qq = art.get_world_poses()
        r = quat_to_matrix(tuple(np.asarray(qq[0], float)))
        return r.T @ (tr[:3] - np.asarray(pp[0], float))

    dt = 0.05

    def run(sec, cmd=(0.0, 0.0, 0.0), tag=""):
        for k in range(round(sec / dt)):
            ctrl.step(sim.t, dt, measured(), cmd)
            sim.advance(dt)
            if k % 10 == 0 and tag:
                tr = robot.truth()
                res["log"].append({"tag": tag, "t": round(sim.t, 1), "right_wrist": [round(float(v), 3) for v in link_pelvis("right_wrist_yaw_link")],
                                   "target": None if ctrl.vr is None else [round(float(v), 3) for v in ctrl.vr[3:6]], "tilt": round(tr["tilt_deg"], 1),
                                   "fwd": round(float(tr["pos"][0]), 2)})

    def Rz(a):
        return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])

    def Ry(a):
        return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])

    def linkR(n):
        tr = np.asarray(art._physics_view.get_link_transforms())[0][idx[n]]
        pp, qq = art.get_world_poses()
        r = quat_to_matrix(tuple(np.asarray(qq[0], float)))
        return r.T @ quat_to_matrix((tr[6], tr[3], tr[4], tr[5]))

    qn = lambda R: [float(v) for v in _matrix_to_quat(R)]                    # noqa: E731
    ctrl.on_arm(sim.t, None)
    run(5.0)
    nl, nr, nt = link_pelvis("left_wrist_yaw_link"), link_pelvis("right_wrist_yaw_link"), link_pelvis("torso_link")
    Rl, Rr, Rt_ = linkR("left_wrist_yaw_link"), linkR("right_wrist_yaw_link"), linkR("torso_link")
    ctrl.vr = [float(v) for v in np.concatenate([nl, nr, nt])]
    ctrl.vro = qn(Rl) + qn(Rr) + qn(Rt_)
    run(4.0)
    R0 = linkR("right_wrist_yaw_link")
    res["neutral_ori_err_deg"] = round(math.degrees(math.acos(max(-1, min(1, (np.trace(Rr.T @ R0) - 1) / 2)))), 1)
    for name, dR in (("z+40", Rz(math.radians(40))), ("y+40", Ry(math.radians(40))), ("y-40", Ry(math.radians(-40))), ("z-40", Rz(math.radians(-40)))):
        ctrl.vro = qn(Rl) + qn(dR @ Rr) + qn(Rt_)
        run(4.0)
        R1 = linkR("right_wrist_yaw_link")
        achieved = R1 @ R0.T                                                 # rotation in the pelvis frame since the neutral hold
        err = dR.T @ achieved
        res["log"].append({"cmd": name, "achieved_rot_deg": round(math.degrees(math.acos(max(-1, min(1, (np.trace(achieved) - 1) / 2)))), 1),
                           "error_vs_cmd_deg": round(math.degrees(math.acos(max(-1, min(1, (np.trace(err) - 1) / 2)))), 1),
                           "wrist_pos_shift_cm": round(float(np.linalg.norm(link_pelvis("right_wrist_yaw_link") - nr)) * 100, 1)})
    res["fallen"] = robot.truth()["fallen"]
    return res


FAILED = False
try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, indent=1, default=str))
    print("ORI_DONE", json.dumps({k: v for k, v in r.items() if k != "log"}), flush=True)
except Exception:
    print("ORI_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
