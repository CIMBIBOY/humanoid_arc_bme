"""Arm tracking with SONIC: a static target per message (the old path) vs the patched deploy's upper_body_trajectory (10 future entries, 0.1 s apart).
Physics only.  python.sh scripts/isaac/traj_mode_test.py --scene <dir> --deploy-dir <d> --deploy-ld <ld> --out result.json [--mode static|traj]"""
from __future__ import annotations

import argparse, json, math, os, sys, traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--mode", default="traj", choices=("static", "traj", "poison"))
ap.add_argument("--target", default="-0.8,-0.2,0.0,1.0,0.0,0.0,0.0", help="right arm joint target (7)")
ap.add_argument("--move-s", type=float, default=3.0)
ap.add_argument("--deploy-dir", required=True)
ap.add_argument("--deploy-ld", default=os.environ.get("LD_LIBRARY_PATH", ""))
ap.add_argument("--out", required=True)
args, _ = ap.parse_known_args()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("traj_mode_test", lidar=False)


def main() -> dict:
    from types import SimpleNamespace
    import numpy as np
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.isaac.sonic import UB_ORDER_MOTOR, sonic_planner_controller_class
    from humanoid_arc_bme.onboard.api.safety import load_limits
    from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, MOTOR_JOINTS, RIGHT_HAND_JOINTS, UPPER_BODY_JOINTS
    from humanoid_arc_bme.onboard.paths import DEFAULT_LIMITS

    bench = Bench(args.scene, "/tmp/traj_run", realtime=True, controller="sonic", role="physics", deploy_dir=args.deploy_dir, deploy_ld=args.deploy_ld, defer_boot=True)
    sim, robot, deploy = bench.sim, bench.robot, bench.deploy
    res = {"mode": args.mode, "boot": deploy.boot(), "log": []}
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

    def reorder(body17):
        return [body17[m - 12] for m in UB_ORDER_MOTOR]

    class Ctl(sonic_planner_controller_class()):
        body_now = None
        traj = None
        def _optional(self):
            if self.body_now is None:
                return {}
            out = {"upper_body_position": reorder(self.body_now), "left_hand_joints": [0.0] * 7, "right_hand_joints": [0.0] * 7}
            if self.traj is not None:
                out["upper_body_trajectory"] = [v for row in self.traj for v in reorder(row)]
            return out

    ctrl = Ctl(Tx(), enabled=True, threaded=False, clock=lambda: sim.t, limits=load_limits(DEFAULT_LIMITS), start_control=True)
    dt = 0.05
    ctrl.on_arm(sim.t, None)

    def tick():
        ctrl.step(sim.t, dt, measured(), (0, 0, 0))
        sim.advance(dt)

    for _ in range(round(5.0 / dt)):
        tick()
    m0 = dict(zip(*[measured().joint_names, measured().joint_pos]))
    hold = [m0[n] for n in UPPER_BODY_JOINTS]
    start = np.array(hold)
    goal = np.array(hold)
    goal[10:17] = [float(v) for v in args.target.split(",")]

    def profile(t):                                                          # rest -> goal over move_s, hold 2 s, back over move_s (min jerk)
        T = args.move_s
        def mj(u):
            u = min(max(u, 0.0), 1.0)
            return 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
        if t < T:
            a = mj(t / T)
        elif t < T + 2.0:
            a = 1.0
        else:
            a = 1.0 - mj((t - T - 2.0) / T)
        return start + (goal - start) * a

    t_total = 2 * args.move_s + 2.0 + 2.0
    errs = []
    t0 = sim.t
    ctrl.set_upper_body(list(profile(0.0)), [0.0] * 7, [0.0] * 7)             # enables the arm path (clamped / rate limited by S1) - then we bypass with our own
    for k in range(round(t_total / dt)):
        t = sim.t - t0
        ctrl.body_now = [float(v) for v in (start if args.mode == "poison" else profile(t))]
        ctrl.traj = [[float(v) for v in profile(t + 0.1 * j)] for j in range(10)] if args.mode in ("traj", "poison") else None
        tick()
        meas = measured()
        mj_ = dict(zip(meas.joint_names, meas.joint_pos))
        q = np.array([mj_[n] for n in UPPER_BODY_JOINTS[10:17]])
        tgt = profile(t)[10:17]
        errs.append(float(np.linalg.norm(q - tgt)))
        if k % 10 == 0:
            res["log"].append({"t": round(t, 2), "err_rad": round(errs[-1], 3), "q_sh_pitch": round(float(q[0]), 3), "tgt_sh_pitch": round(float(tgt[0]), 3),
                               "q_elbow": round(float(q[3]), 3), "tgt_elbow": round(float(tgt[3]), 3), "tilt": round(robot.truth()["tilt_deg"], 1)})
    e = np.array(errs)
    res["rms_err_rad"] = round(float(np.sqrt(np.mean(e ** 2))), 3)
    res["max_err_rad"] = round(float(e.max()), 3)
    res["fallen"] = robot.truth()["fallen"]
    return res


FAILED = False
try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, indent=1, default=str))
    print("TRAJ_DONE", json.dumps({k: v for k, v in r.items() if k != "log"}), flush=True)
except Exception:
    print("TRAJ_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
