"""B4.5-style test (docs/plan/B-robot-g1.md): one arm joint at a time, +-0.1 rad and +-0.3 rad steps (min-jerk 1 s ramp, 6 s hold) while SONIC stands.
Reports per case: steady-state joint error (last 2 s of the hold) and the change in pelvis tilt vs the standing baseline, pelvis drift. Physics only.
python.sh scripts/isaac/arm_balance_test.py --scene <dir> --deploy-dir <d> --deploy-ld <ld> --out result.json"""
from __future__ import annotations

import argparse, json, math, os, sys, traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--amps", default="0.1,0.3")
ap.add_argument("--joints", default="10,11,13,3", help="indices into UPPER_BODY_JOINTS (waist 0-2, left arm 3-9, right arm 10-16)")
ap.add_argument("--deploy-dir", required=True)
ap.add_argument("--deploy-ld", default=os.environ.get("LD_LIBRARY_PATH", ""))
ap.add_argument("--walk-runs", type=int, default=0, help="after the cases: N times hold an arm pose (right shoulder pitch -0.3, elbow +0.3 from rest) and walk 0.4 m/s for 4 s")
ap.add_argument("--controller", choices=("sonic", "wbc"), default=os.environ.get("HUMANOID_ARC_CONTROLLER", "sonic"), help="wbc = isaac/wbc.py (NVIDIA Decoupled WBC, lockstep; HUMANOID_ARC_WBC_GCOMP=1 for arm gravity compensation)")
ap.add_argument("--out", required=True)
args, _ = ap.parse_known_args()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("arm_balance_test", lidar=False)


def main() -> dict:
    from types import SimpleNamespace
    import numpy as np
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.isaac.sonic import UB_ORDER_MOTOR, sonic_planner_controller_class
    from humanoid_arc_bme.onboard.api.safety import load_limits
    from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, MOTOR_JOINTS, RIGHT_HAND_JOINTS, UPPER_BODY_JOINTS
    from humanoid_arc_bme.onboard.paths import DEFAULT_LIMITS

    bench = Bench(args.scene, "/tmp/armbal_run", realtime=True, controller=args.controller, role="physics", deploy_dir=args.deploy_dir, deploy_ld=args.deploy_ld, defer_boot=True)
    sim, robot, deploy = bench.sim, bench.robot, bench.deploy
    res = {"boot": deploy.boot() if hasattr(deploy, "boot") else "lockstep (no boot)", "controller": args.controller,
           "variant": os.environ.get("HUMANOID_ARC_SONIC_VARIANT", "release") if args.controller == "sonic" else f"wbc gravity_comp={getattr(deploy, 'gravity_comp', None)}", "cases": []}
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
        return [body17[m - 12] for m in UB_ORDER_MOTOR] if args.controller == "sonic" else list(body17)   # WBC: UPPER_BODY_JOINTS order

    from humanoid_arc_bme.onboard.runtime.groot_controller import GrootPlannerController

    class Ctl(sonic_planner_controller_class() if args.controller == "sonic" else GrootPlannerController):
        body_now = None
        def _optional(self):
            if self.body_now is None:
                return {}
            return {"upper_body_position": reorder(self.body_now), "left_hand_joints": [0.0] * 7, "right_hand_joints": [0.0] * 7}

    ctrl = Ctl(Tx(), enabled=True, threaded=False, clock=lambda: sim.t, limits=load_limits(DEFAULT_LIMITS), start_control=True)
    dt = 0.05
    ctrl.on_arm(sim.t, None)

    walk_cmd = [(0.0, 0.0, 0.0)]

    def tick():
        ctrl.step(sim.t, dt, measured(), walk_cmd[0])
        sim.advance(dt)

    for _ in range(round(5.0 / dt)):
        tick()
    mm = dict(zip(measured().joint_names, measured().joint_pos))
    rest = np.array([mm[n] for n in UPPER_BODY_JOINTS])
    ctrl.set_upper_body(list(rest), [0.0] * 7, [0.0] * 7)
    cur = rest.copy()
    ctrl.body_now = [float(v) for v in cur]

    def q_ub():
        m = dict(zip(measured().joint_names, measured().joint_pos))
        return np.array([m[n] for n in UPPER_BODY_JOINTS])

    def move(goal, seconds, sample=None):
        nonlocal cur
        a0 = cur.copy()
        for k in range(round(seconds / dt)):
            u = min((k + 1) * dt / 1.0, 1.0)
            cur = a0 + (goal - a0) * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)
            ctrl.body_now = [float(v) for v in cur]
            tick()
            if sample is not None:
                sample(k * dt)

    def pel():
        p, _ = art.get_world_poses()
        return np.asarray(p[0], float)

    tilts = []
    move(rest, 4.0, lambda t: tilts.append(robot.truth()["tilt_deg"]))
    base_tilt = float(np.mean(tilts))
    res["baseline_tilt_deg"] = round(base_tilt, 2)
    res["rest_pose_err_rad"] = round(float(np.abs(q_ub() - rest).max()), 3)
    for ji in [int(v) for v in args.joints.split(",")]:
        for amp in [float(v) for v in args.amps.split(",")]:
            for sign in (1.0, -1.0):
                goal = rest.copy()
                goal[ji] += sign * amp
                p0 = pel()
                tl, qs = [], []
                def samp(t):
                    if t > 4.0:
                        tl.append(robot.truth()["tilt_deg"])
                        qs.append(q_ub()[ji])
                move(goal, 6.0, samp)
                tgt = goal[ji]
                case = {"joint": UPPER_BODY_JOINTS[ji], "target_rad": round(float(sign * amp), 2), "ss_err_rad": round(float(np.mean(qs) - tgt), 3),
                        "tilt_change_deg": round(float(np.mean(tl) - base_tilt), 2), "tilt_max_change_deg": round(float(np.max(tl) - base_tilt), 2),
                        "pelvis_move_cm": round(float(np.linalg.norm((pel() - p0)[:2])) * 100, 1), "fallen": bool(robot.truth()["fallen"])}
                res["cases"].append(case)
                print("CASE", json.dumps(case), flush=True)
                move(rest, 3.0)
                if case["fallen"]:
                    return res
    res["walks"] = []
    for w in range(args.walk_runs):
        goal = rest.copy()
        goal[10] -= 0.3                                                  # right shoulder pitch
        goal[13] += 0.3                                                  # right elbow
        move(goal, 2.0)
        p0, errs, tl = pel(), [], []
        walk_cmd[0] = (0.4, 0.0, 0.0)
        move(goal, 4.0, lambda t: (errs.append(float(np.abs(q_ub()[10:17] - goal[10:17]).max())), tl.append(robot.truth()["tilt_deg"])))
        walk_cmd[0] = (0.0, 0.0, 0.0)
        move(goal, 3.0, lambda t: (errs.append(float(np.abs(q_ub()[10:17] - goal[10:17]).max())), tl.append(robot.truth()["tilt_deg"])))
        rec = {"walked_m": round(float(np.linalg.norm((pel() - p0)[:2])), 2), "arm_err_max_rad": round(max(errs), 3),
               "arm_err_median_rad": round(float(np.median(errs)), 3), "tilt_max_change_deg": round(max(tl) - base_tilt, 2), "fallen": bool(robot.truth()["fallen"])}
        res["walks"].append(rec)
        print("WALK", json.dumps(rec), flush=True)
        move(rest, 2.0)
        if rec["fallen"]:
            break
    if hasattr(deploy, "status"):
        res["controller_status"] = deploy.status()
    return res


FAILED = False
try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, indent=1, default=str))
    print("ARMBAL_DONE", flush=True)
except Exception:
    print("ARMBAL_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
