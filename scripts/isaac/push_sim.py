"""Push test (physics only, real SONIC deploy): walk at a commanded speed, push the pelvis with a known force for a while, record
command vs the robot's real motion. Gives the numbers for a "someone is moving the robot" detector.

    push_sim.py --scene S --deploy-dir D --deploy-ld L --out result.json [--vx 0.35] [--wz 0] [--push dir:force_N:seconds]

dir = fwd | back | left | right (robot frame at the time of the push). No --push = baseline walk (what normal gait looks like).
Truth velocities come from the simulator (the robot would use its odometry); the log is at 20 Hz.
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
for a in ("--scene", "--deploy-dir", "--deploy-ld", "--out"):
    ap.add_argument(a, required=True)
ap.add_argument("--vx", type=float, default=0.35)
ap.add_argument("--wz", type=float, default=0.0)
ap.add_argument("--push", default="", help="dir:force_N:seconds, e.g. left:80:0.5")
ap.add_argument("--push-at", type=float, default=6.0, help="seconds after the walk command starts")
ap.add_argument("--seconds", type=float, default=14.0, help="walk command duration")
ap.add_argument("--warmup", type=float, default=6.0, help="seconds standing before the command (the deploy settles)")
ap.add_argument("--detect", action="store_true", help="switch the runtime's push guard on (nav/disturbance_guard, pose from the simulator's localizer)")
ap.add_argument("--release-at", type=float, default=0.0, help="with --detect: release the key at this time for 1.5 s, then hold again (0 = never)")
ap.add_argument("--stand", action="store_true", help="command zero (standing) instead of walking")
args = ap.parse_args()

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("push_sim", lidar=False)
START = (4.4, 1.2, 0.0)


def main() -> dict:
    from types import SimpleNamespace

    import numpy as np

    from humanoid_arc_bme.isaac import g1_model
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.isaac.sonic import sonic_planner_controller_class
    from humanoid_arc_bme.onboard.api.safety import load_limits
    from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, MOTOR_JOINTS, RIGHT_HAND_JOINTS
    from humanoid_arc_bme.onboard.paths import DEFAULT_LIMITS

    from humanoid_arc_bme.isaac import session as SS
    SS.DEFAULT_LIMITS = Path(__file__).resolve().parents[2] / "config" / "g1_limits_today.yaml"   # the run profile (was a private copy of the robot tree)
    bench = Bench(args.scene, "/tmp/push_sim_run", controller="sonic", deploy_dir=args.deploy_dir, deploy_ld=args.deploy_ld, realtime=True,
                  defer_boot=True, role="full", ctrl_extra={"facing_state_path": "/tmp/push_sim_facing.json"})
    ses, sim, robot = bench.ses, bench.sim, bench.robot
    art = robot.art
    bench.start_controller()

    class NoObstacle:
        heading_aware = False

        def __call__(self, direction, heading=0.0):
            return math.inf                              # empty floor: this test is about the motion, not the guard

    ses.rt.obstacle.distance = NoObstacle()
    if args.detect:
        from humanoid_arc_bme.onboard.nav.disturbance_guard import DisturbanceGuard

        def pose_now():
            est = ses.localizer.estimate(sim.t)
            return None if est is None or not est.healthy else (est.pose.position[0], est.pose.position[1], est.pose.yaw())

        ses.rt.push_guard, ses.rt.push_pose = DisturbanceGuard(), pose_now
    # --- the push: a force on the pelvis link for `dur` seconds, re-applied every physics step
    T0 = [0.0]
    push = {"on": False, "dir": None, "force": 0.0}
    pelvis = None
    force_ok = [None]
    if args.push:
        pd, pf, pdur = args.push.split(":")
        push["dir"], push["force"], push["dur"] = pd, float(pf), float(pdur)
        from isaacsim.core.prims import RigidPrim
        pelvis = RigidPrim(robot.prim_path + "/pelvis", name="pelvis_push")
        pelvis.initialize()
    local = {"fwd": (1, 0, 0), "back": (-1, 0, 0), "left": (0, 1, 0), "right": (0, -1, 0)}

    res: dict = {"args": vars(args), "log": []}
    for attempt in range(4):
        ses.external_heartbeat = True
        sim.render_paused = False
        bench.reset(START)
        ses.external_heartbeat = False
        ses.mode, ses.teleop, ses.held = "teleop", (0.0, 0.0, 0.0), False
        ses.run(4.0)
        ok, why = ses.arm()
        ses.run(args.warmup)
        tr = robot.truth()
        if ok and ses.rt.sup.armed and not tr["fallen"]:
            break
        print("PUSH_START_RETRY", attempt, ok, why, flush=True)
    res["start"] = {"ok": bool(ok), "why": why}

    def apply_push(_s):
        if pelvis is None:
            return
        tt = sim.t - T0[0]
        push["on"] = args.push_at <= tt < args.push_at + push["dur"]      # timed here, in the physics step (the outer loop steps ~0.5 s)
        if not push["on"]:
            return
        yaw = robot.truth()["yaw"]
        ux, uy, _ = local[push["dir"]]
        f = push["force"] * np.array([ux * math.cos(yaw) - uy * math.sin(yaw), ux * math.sin(yaw) + uy * math.cos(yaw), 0.0])
        pelvis.apply_forces(f[None], is_global=True)

    if pelvis is not None:
        sim.every(sim.dt, apply_push)                   # every physics step

    def body_motion():
        tr = robot.truth()
        vel = np.asarray(art.get_velocities()[0], float)
        yaw = tr["yaw"]
        vb = np.array([math.cos(yaw) * vel[0] + math.sin(yaw) * vel[1], -math.sin(yaw) * vel[0] + math.cos(yaw) * vel[1]])
        return tr, vb, float(vel[5])

    dt = 0.05
    t0 = sim.t
    T0[0] = t0
    state = {"cmd": (0.0, 0.0, 0.0)}

    def sample(_s):
        tr, vb, wz = body_motion()
        res["log"].append({"t": round(sim.t - t0, 3), "cmd": list(state["cmd"]), "last_cmd": [round(float(v), 3) for v in ses.rt.last_cmd], "vx": round(float(vb[0]), 3),
                           "vy": round(float(vb[1]), 3), "wz": round(wz, 3), "x": round(tr["pos"][0], 3), "y": round(tr["pos"][1], 3), "yaw": round(tr["yaw"], 3),
                           "tilt": round(tr["tilt_deg"], 1), "pushing": bool(push["on"]), "fallen": tr["fallen"], "pushed": None if ses.rt.pushed is None else ses.rt.pushed["why"], "held": bool(ses.held)})

    sim.every(0.05, sample)
    pos_push0 = None
    while sim.t - t0 < args.seconds:
        t = sim.t - t0
        cmd = (0.0, 0.0, 0.0) if args.stand else (args.vx, 0.0, args.wz)
        ses.held = not (args.release_at and args.release_at <= t < args.release_at + 1.5)
        ses.teleop = cmd
        state["cmd"] = cmd
        ses.run(dt)
        tr = robot.truth()
        if tr["fallen"]:
            break
    tr = robot.truth()
    res["fallen"] = tr["fallen"]
    res["pushed"] = ses.rt.pushed
    res["final_xy"] = tr["pos"][:2]
    return res


FAILED = False
try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, indent=1, default=str))
    print("PUSH_SIM_DONE", json.dumps({k: v for k, v in r.items() if k != "log"}, default=str), flush=True)
except Exception:
    print("PUSH_SIM_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
