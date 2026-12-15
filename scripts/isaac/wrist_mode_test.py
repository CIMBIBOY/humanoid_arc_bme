"""SONIC task-space wrist input (planner field vr_position: left wrist, right wrist, torso, root frame) vs the joint-target input: how well does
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
        def _optional(self):
            return {} if self.vr is None else {"vr_position": self.vr}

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

    ctrl.on_arm(sim.t, None)
    run(5.0)
    neutral = np.concatenate([link_pelvis("left_wrist_yaw_link"), link_pelvis("right_wrist_yaw_link"), link_pelvis("torso_link")])
    res["neutral"] = [round(float(v), 3) for v in neutral]
    ctrl.vr = [float(v) for v in neutral]
    run(4.0, tag="same-as-neutral")                                          # switching to the teleop mode with the arms where they are
    d = np.array([float(v) for v in args.delta.split(",")])
    for k in range(1, 9):                                                    # ramp the right wrist over 4 s
        tgt = neutral.copy()
        tgt[3:6] += d * k / 8.0
        ctrl.vr = [float(v) for v in tgt]
        run(0.5, tag="ramp")
    run(5.0, cmd=(args.walk, 0.0, 0.0), tag="hold")
    res["err_cm_final"] = round(float(np.linalg.norm(np.array(ctrl.vr[3:6]) - link_pelvis("right_wrist_yaw_link"))) * 100, 1)
    res["fallen"] = robot.truth()["fallen"]
    return res


FAILED = False
try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, indent=1, default=str))
    print("WRIST_DONE", json.dumps({k: v for k, v in r.items() if k != "log"}), flush=True)
except Exception:
    print("WRIST_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
