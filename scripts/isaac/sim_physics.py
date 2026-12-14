"""The physics half of the two-process SONIC simulator (see humanoid_arc_bme/isaac/remote.py).

    python.sh scripts/isaac/sim_physics.py --scene <scene dir> --deploy-dir <gear_sonic_deploy> --deploy-ld <LD_LIBRARY_PATH> --link-file <path>

The scene, the simulated G1 and NVIDIA's real deploy (DDS on loopback, started here, root held until the operator arms), no sensors and no
rendering, so the physics is smooth in wall-clock time. It publishes the robot's state for the render process (`sim_ui.py --physics-link
<path>`) and takes planner messages, reset and restart from it. Runs until killed or --seconds.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--deploy-dir", required=True)
ap.add_argument("--deploy-ld", default=os.environ.get("LD_LIBRARY_PATH", ""))
ap.add_argument("--link-file", required=True, help="written here (mode 600) with the ports and the token for the render process")
ap.add_argument("--seconds", type=float, default=3600.0)
ap.add_argument("--run-dir", default=None)
ap.add_argument("--add-obstacles", default="", help="test boxes 'x,y,w,d,h;...' (the same as the render process shows)")
args, _ = ap.parse_known_args()

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("sim_physics", lidar=False)


def main() -> None:
    import numpy as np
    from humanoid_arc_bme.isaac import g1_model
    from humanoid_arc_bme.isaac.remote import StatePublisher
    from humanoid_arc_bme.isaac.scenarios import Bench

    run_dir = args.run_dir or f"/tmp/sim_physics_{os.getpid()}"
    boxes = [tuple(float(v) for v in o.split(",")) for o in args.add_obstacles.split(";") if o.strip()]

    def add_boxes(_b):
        from isaacsim.core.api.objects import FixedCuboid
        for i, (ox, oy, ow, od, oh) in enumerate(boxes):
            FixedCuboid(f"/World/TestBox{i}", position=np.array([ox, oy, oh / 2.0]), scale=np.array([ow, od, oh]))

    bench = Bench(args.scene, run_dir, realtime=True, controller="sonic", role="physics", deploy_dir=args.deploy_dir, deploy_ld=args.deploy_ld,
                  defer_boot=True, setup_hook=(add_boxes if boxes else None))
    server = StatePublisher(bench.robot, args.link_file)
    sim, robot, deploy = bench.sim, bench.robot, bench.deploy
    sim.every(0.02, lambda s: server.publish(s.t, deploy))                 # 50 Hz, in the physics callback
    print("SIM_PHYSICS_BOOTING", flush=True)
    bench.boot_info = deploy.boot()                                         # steps the simulation (root held) until the deploy has initialised
    print("SIM_PHYSICS_READY", bench.boot_info, flush=True)

    def put_robot(x: float, y: float, yaw: float) -> None:
        art = robot.art
        art.set_world_poses(np.array([[x, y, g1_model.ROOT_HEIGHT]]), np.array([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]]))
        art.set_velocities(np.zeros((1, 6)))
        q0 = np.zeros(len(robot.dof_names))
        q0[robot.i_motor] = bench.start_pose
        art.set_joint_positions(q0[None])
        art.set_joint_velocities(np.zeros((1, len(q0))))
        bench.box.set_world_pose(bench.box_home)
        bench.box.set_linear_velocity(np.zeros(3))

    import signal
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(True))              # leave the loop so the deploy child is closed
    t_end = time.time() + args.seconds
    while time.time() < t_end and not stop:
        sim.step()
        for m in server.poll_control():
            if m["type"] == "planner":
                deploy.on_message(m["raw"], sim.t)
            elif m["type"] == "reset":
                put_robot(*m["pose"])
            elif m["type"] == "restart":
                deploy.restart()
            elif m["type"] == "reboot":                                     # scenario reset: fresh deploy at the pose set just before
                print("SIM_PHYSICS_REBOOT", deploy.reboot(), flush=True)
            elif m["type"] == "door":
                bench.apply_door(m["id"], m["angle"])
                print("SIM_PHYSICS_DOOR", m["id"], round(m["angle"], 3), flush=True)
        if not deploy.running and not deploy.stop_requested:               # it gave up by itself (e.g. this process was paused by the machine guard)
            print("SIM_PHYSICS_DEPLOY_LOST, restarting", flush=True)
            put_robot(*bench.home)
            deploy.restart()
            server.epoch += 1                                              # the UI process learns of it through the state head and disarms / resets its facing
    print("SIM_PHYSICS_DONE", flush=True)
    server.close()


FAILED = False
try:
    main()
except Exception:
    print("SIM_PHYSICS_TRACEBACK", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    try:
        if "bench" in globals() and hasattr(bench.deploy, "close"):
            bench.deploy.close()
    except Exception:  # noqa: BLE001
        pass
    app.close()
if FAILED:
    sys.exit(1)
