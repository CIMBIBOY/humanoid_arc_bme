"""Does SONIC hold IDEL_SQUAT? Boot the real deploy (physics only), stand 4 s, command GrootPlannerController.set_posture((mode, height)) for
--hold s with the upper body left to SONIC (arms still), then clear the posture and stand 4 s. Logs pelvis height, tilt and xy drift every 0.1 s.

    python.sh scripts/isaac/squat_test.py --scene <scene> --deploy-dir <..> --deploy-ld <..> [--mode 4] [--height 0.5] [--hold 5] --out r.json
"""
import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--deploy-dir", required=True)
ap.add_argument("--deploy-ld", default=os.environ.get("LD_LIBRARY_PATH", ""))
ap.add_argument("--mode", type=int, default=4)
ap.add_argument("--height", type=float, default=0.5)
ap.add_argument("--hold", type=float, default=5.0)
ap.add_argument("--out", required=True)
args, _ = ap.parse_known_args()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("squat_test", lidar=False)


def main():
    from types import SimpleNamespace

    import numpy as np

    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.isaac.sonic import sonic_planner_controller_class
    from humanoid_arc_bme.onboard.api.safety import load_limits
    from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, MOTOR_JOINTS, RIGHT_HAND_JOINTS
    from humanoid_arc_bme.onboard.paths import DEFAULT_LIMITS

    bench = Bench(args.scene, "/tmp/squat_run", realtime=True, controller="sonic", role="physics", deploy_dir=args.deploy_dir, deploy_ld=args.deploy_ld, defer_boot=True)
    sim, robot, deploy = bench.sim, bench.robot, bench.deploy
    art = robot.art
    res = {"args": vars(args), "boot": deploy.boot(), "log": []}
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
    p0 = None

    def run(seconds, tag):
        nonlocal p0
        t_end = sim.t + seconds
        while sim.t < t_end:
            ctrl.step(sim.t, dt, measured(), (0.0, 0.0, 0.0))
            sim.advance(dt)
            tr = robot.truth()
            if p0 is None:
                p0 = tr["pos"]
            if int(round(sim.t / dt)) % 2 == 0:
                q = dict(zip(MOTOR_JOINTS, measured().joint_pos[:29]))
                res["log"].append({"t": round(sim.t, 2), "phase": tag, "pelvis_z": round(tr["pos"][2], 3), "tilt": round(tr["tilt_deg"], 1),
                                   "xy_drift": round(math.dist(tr["pos"][:2], p0[:2]), 3), "knee_l": round(q["left_knee_joint"], 2), "hip_pitch_l": round(q["left_hip_pitch_joint"], 2),
                                   "fallen": tr["fallen"]})

    run(4.0, "stand")
    ctrl.set_posture((args.mode, args.height))
    run(args.hold, "squat")
    ctrl.set_posture(None)
    run(4.0, "stand_again")
    L = res["log"]
    for ph in ("stand", "squat", "stand_again"):
        P = [x for x in L if x["phase"] == ph]
        res[ph] = {"pelvis_z_min": min(x["pelvis_z"] for x in P), "pelvis_z_end": P[-1]["pelvis_z"], "tilt_max": max(x["tilt"] for x in P),
                   "xy_drift_end": P[-1]["xy_drift"], "knee_end": P[-1]["knee_l"], "fallen": any(x["fallen"] for x in P)}
    return res


FAILED = False
try:
    r = main()
    Path(args.out).write_text(json.dumps(r, indent=1))
    print("SQUAT_DONE", json.dumps({k: v for k, v in r.items() if k != "log"}), flush=True)
except Exception:
    print("SQUAT_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
