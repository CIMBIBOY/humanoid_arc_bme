"""Diagnostic (WBC agent): replicate pick_skill_sim.py's start (Bench physics, table + cup in front, teleport to HOME, 5 s with a zero
command through GrootPlannerController) and log the pelvis pose, tilt and controller status every 0.25 s.
    python.sh scripts/isaac/wbc_start_diag.py --scene <dir> [--controller wbc|standin] [--no-table] --out r.json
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
ap.add_argument("--deploy-dir", default="")
ap.add_argument("--deploy-ld", default="")
ap.add_argument("--controller", default="wbc", choices=("wbc", "standin"))
ap.add_argument("--no-table", action="store_true")
ap.add_argument("--place-after", type=float, default=0.0, help="park the table far away, place it relative to the robot after this many s (as pick_skill_sim)")
ap.add_argument("--seconds", type=float, default=6.0)
ap.add_argument("--edge", type=float, default=0.11, help="object distance from the table's near edge (pick_skill_sim --edge)")
ap.add_argument("--out", required=True)
args, _ = ap.parse_known_args()
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("wbc_start_diag", lidar=False)
HOME, TABLE = (1.262, 0.988), (0.60, 0.60, 0.76)


def main() -> dict:
    from types import SimpleNamespace

    import numpy as np

    from humanoid_arc_bme.isaac import g1_model
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.onboard.api.safety import load_limits
    from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, MOTOR_JOINTS, RIGHT_HAND_JOINTS
    from humanoid_arc_bme.onboard.paths import DEFAULT_LIMITS
    from humanoid_arc_bme.onboard.runtime.groot_controller import GrootPlannerController

    yaw = math.pi / 2
    face, left = np.array([0.0, 1.0]), np.array([-1.0, 0.0])
    pxy = np.array(HOME)
    obj_xy = pxy + face * 0.275 + left * -0.35
    table_c = np.array([*(obj_xy + face * (TABLE[1] / 2 - args.edge) - left * -0.35), TABLE[2] / 2])

    made = {}

    def hook(b):
        from isaacsim.core.api.objects import FixedCuboid
        if not args.no_table:
            made["t"] = FixedCuboid("/World/ScratchTable", position=table_c + (np.array([50.0, 50.0, 0.0]) if args.place_after > 0 else 0.0), scale=np.array(TABLE), color=np.array([0.55, 0.4, 0.3]))

    bench = Bench(args.scene, "/tmp/wbc_start_diag", realtime=True, controller=args.controller, role="physics", defer_boot=True, setup_hook=hook)
    sim, robot, deploy = bench.sim, bench.robot, bench.deploy
    art = robot.art
    res = {"controller": args.controller, "table": not args.no_table, "table_c": table_c.tolist(), "home_bench": list(bench.home), "trace": []}
    res["pose_before_teleport"] = [round(float(v), 3) for v in np.asarray(art.get_world_poses()[0]).reshape(-1)]
    art.set_world_poses(np.array([[pxy[0], pxy[1], g1_model.ROOT_HEIGHT]]), np.array([[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]]))
    art.set_velocities(np.zeros((1, 6)))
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

    ctrl = GrootPlannerController(Tx(), enabled=True, threaded=False, clock=lambda: sim.t, limits=load_limits(DEFAULT_LIMITS), start_control=True,
                                  upper_body_order="ours")
    ctrl.on_arm(sim.t, None)
    dt = 0.05
    placed = False
    for k in range(round(args.seconds / dt)):
        if args.place_after > 0 and not placed and sim.t >= args.place_after and "t" in made:
            tr = robot.truth()
            y_ = float(tr["yaw"]); f_ = np.array([math.cos(y_), math.sin(y_)]); l_ = np.array([-f_[1], f_[0]])
            o_ = np.array(tr["pos"][:2]) + f_ * 0.275 + l_ * -0.35
            tc = np.array([*(o_ + f_ * (TABLE[1] / 2 - args.edge) - l_ * -0.35), TABLE[2] / 2])
            made["t"].set_world_pose(tc, np.array([math.cos(y_ / 2), 0.0, 0.0, math.sin(y_ / 2)]))
            res["table_placed"] = {"t": round(sim.t, 2), "pelvis": [round(float(v), 3) for v in tr["pos"]], "table_c": tc.tolist()}
            placed = True
        ctrl.step(sim.t, dt, measured(), (0.0, 0.0, 0.0))
        sim.advance(dt)
        if k % 5 == 0:
            tr = robot.truth()
            st = deploy.status() if hasattr(deploy, "status") else {}
            res["trace"].append({"t": round(sim.t, 2), "xyz": [round(float(v), 3) for v in tr["pos"]], "yaw_deg": round(math.degrees(tr["yaw"]), 1),
                                 "tilt": round(tr["tilt_deg"], 1), "holding": getattr(deploy, "holding", None), "policy": st.get("policy"),
                                 "cmd": st.get("cmd"), "band_pose": st.get("band_pose"), "band_captures": st.get("band_captures"),
                                 "waist_corr": st.get("waist_corr")})
            print("T", json.dumps(res["trace"][-1]), flush=True)
    return res


FAILED = False
try:
    r = main()
    Path(args.out).write_text(json.dumps(r, indent=1, default=str))
except Exception:
    print("DIAG_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
sys.exit(1 if FAILED else 0)
