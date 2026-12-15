"""The physics half of the two-process SONIC simulator (see humanoid_arc_bme/isaac/remote.py).

    python.sh scripts/isaac/sim_physics.py --scene <scene dir> --deploy-dir <gear_sonic_deploy> --deploy-ld <LD_LIBRARY_PATH> --link-file <path>

The scene, the simulated G1 and NVIDIA's real deploy (DDS on loopback, started here, root held until the operator arms), no sensors and no
rendering, so the physics is smooth in wall-clock time. With --behaviour the behaviour supervisor owns SONIC instead (isaac/supervised.py,
docs/behaviour_chain.md): the robot starts lying on its back, this process starts the supervisor, and the operator's get-up, stop and damp
come from the page in the render process through the supervisor's control socket. It publishes the robot's state for the render process (`sim_ui.py --physics-link
<path>`) and takes planner messages, reset and restart from it. Runs until killed or --seconds.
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
ap.add_argument("--deploy-dir", default=os.environ.get("DEPLOY"), help="the gear_sonic_deploy folder; default env DEPLOY")
ap.add_argument("--deploy-ld", default=os.environ.get("LDP") or os.environ.get("LD_LIBRARY_PATH", ""), help="LD_LIBRARY_PATH of the deploy; default env LDP, else LD_LIBRARY_PATH")
ap.add_argument("--link-file", required=True, help="written here (mode 600) with the ports and the token for the render process")
ap.add_argument("--seconds", type=float, default=3600.0)
ap.add_argument("--run-dir", default=None)
ap.add_argument("--behaviour", action="store_true", help="the behaviour supervisor owns SONIC (it is started here); the robot starts lying on its back")
ap.add_argument("--port-base", type=int, default=5900, help="--behaviour: four consecutive loopback TCP ports (deploy output, supervisor control, gateway input, SONIC input)")
ap.add_argument("--overrun-factor", type=float, default=0.0, help="--behaviour, SIM ONLY on a loaded shared PC: the get-up runner's loop-overrun factor (0 = the layout as pinned)")
ap.add_argument("--floor-thick", type=float, default=1.0, help="--behaviour: floor slab thickness (m), so a fast fall does not tunnel")
ap.add_argument("--seed", type=int, default=1, help="--behaviour: the lying start pose's joint jitter")
ap.add_argument("--sim-push-file", default=None, help="SIM ONLY: a file the showcase driver drops {\"dir\", \"speed\"} into; the push (a root velocity step, isaac/sim_push.py) is applied once and the file deleted")
ap.add_argument("--trace", action="store_true", help="write run_dir/truth_trace.npz at the end: 50 Hz ground truth of the pelvis and both feet (for a fall analysis next to the supervisor's fire_N.npz)")
ap.add_argument("--state-log", default=None, metavar="DIR", help="log the robot's root pose and all joint positions (isaac/replay.py, replay_log.py) into DIR for the offline video renderer (scripts/isaac/replay_render.py); e2e.sh: $OUT/replay")
ap.add_argument("--state-log-hz", type=float, default=100.0, help="--state-log: samples per second of simulation time")
ap.add_argument("--add-obstacles", default="", help="test boxes 'x,y,w,d,h;...' (the same as the render process shows)")
args, _ = ap.parse_known_args()
if not args.deploy_dir:
    sys.exit("sim_physics.py: --deploy-dir (or env DEPLOY) is required")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("sim_physics", lidar=False)


class TruthTrace:
    """--trace: t, pelvis position / quaternion (w x y z) / linear velocity and the world position of both ankle-roll links, every call."""
    LINKS = ("pelvis", "left_ankle_roll_link", "right_ankle_roll_link")

    def __init__(self, robot):
        import numpy as np
        self.np, self.view = np, robot.art._physics_view
        names = list(robot.art.body_names)
        self.idx = [names.index(n) for n in self.LINKS]
        self.rows: list = []

    def sample(self, t: float) -> None:
        tr = self.np.asarray(self.view.get_link_transforms())[0][self.idx]
        ve = self.np.asarray(self.view.get_link_velocities())[0][self.idx[0]]
        self.rows.append((t, *tr[0][:3], tr[0][6], *tr[0][3:6], *ve[:3], *tr[1][:3], *tr[2][:3]))

    def save(self, path: Path) -> None:
        a = self.np.array(self.rows, float)
        names = ("t", "pelvis_x", "pelvis_y", "pelvis_z", "pelvis_qw", "pelvis_qx", "pelvis_qy", "pelvis_qz", "pelvis_vx", "pelvis_vy", "pelvis_vz",
                 "lfoot_x", "lfoot_y", "lfoot_z", "rfoot_x", "rfoot_y", "rfoot_z")
        self.np.savez_compressed(path, **{n: a[:, i] for i, n in enumerate(names)})


def main() -> None:
    global bench
    import numpy as np
    from humanoid_arc_bme.isaac import g1_model
    from humanoid_arc_bme.isaac import supervised as SV
    from humanoid_arc_bme.isaac.remote import StatePublisher
    from humanoid_arc_bme.isaac.scenarios import Bench

    run_dir = args.run_dir or f"/tmp/sim_physics_{os.getpid()}"
    boxes = [tuple(float(v) for v in o.split(",")) for o in args.add_obstacles.split(";") if o.strip()]

    def add_boxes(_b):
        from isaacsim.core.api.objects import FixedCuboid
        for i, (ox, oy, ow, od, oh) in enumerate(boxes):
            FixedCuboid(f"/World/TestBox{i}", position=np.array([ox, oy, oh / 2.0]), scale=np.array([ow, od, oh]))

    ports = SV.Ports.from_base(args.port_base) if args.behaviour else None
    if ports and ports.busy():
        raise SystemExit(f"--behaviour: ports in use: {ports.busy()}")
    hooks = [h for h in (add_boxes if boxes else None, SV.stage_hook(args.floor_thick) if ports else None) if h]
    bench = Bench(args.scene, run_dir, realtime=True, controller="sonic", role="physics", deploy_dir=args.deploy_dir, deploy_ld=args.deploy_ld,
                  defer_boot=True, setup_hook=(lambda b: [h(b) for h in hooks]) if hooks else None, supervisor=ports)
    if ports:
        SV.finish_world(bench)
    server = StatePublisher(bench.robot, args.link_file, supervisor=ports)
    sim, robot, deploy = bench.sim, bench.robot, bench.deploy
    sim.every(0.02, lambda s: server.publish(s.t, deploy))                 # 50 Hz, in the physics callback
    trace = TruthTrace(robot) if args.trace else None
    if trace:
        sim.every(0.02, lambda s: trace.sample(s.t))
    state_log = None
    if args.state_log:
        from humanoid_arc_bme.isaac.replay import RobotLog
        state_log = RobotLog.attach(sim, robot, args.state_log, args.state_log_hz)
    print("SIM_PHYSICS_BOOTING", flush=True)
    sup_dir = Path(run_dir) / "sup"
    if ports:                                                               # the supervisor starts SONIC at the operator's get-up
        x, y, yaw = bench.home
        SV.spawn_lying(bench, (x, y), yaw, np.random.default_rng(args.seed))
        sim.advance(2.0)
        SUPERVISOR["proc"] = SV.start_supervisor(SV.sim_config(ports, sup_dir, bench.link.domain, args.deploy_dir, args.deploy_ld, args.overrun_factor),
                                                 Path(run_dir), os.environ["ISAAC_PYSH"])
        SUPERVISOR.update(link=deploy.link, port=ports.sonic, dir=sup_dir)
        print(f"SIM_PHYSICS_SUPERVISOR pid {SUPERVISOR['proc'].pid} control {ports.control_endpoint} gateway {ports.input_endpoint}", flush=True)
    else:
        bench.boot_info = deploy.boot()                                     # steps the simulation (root held) until the deploy has initialised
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

    from humanoid_arc_bme.isaac import sim_push as SP
    push_file = SP.PushFile(args.sim_push_file) if args.sim_push_file else None
    import signal
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(True))              # leave the loop so the deploy child is closed
    t_end = time.time() + args.seconds
    while time.time() < t_end and not stop:
        sim.step()
        req = push_file.take() if push_file else None
        if req is not None:                                                 # SIM ONLY: the demo's push, in the robot's heading frame
            if "error" in req:
                print("SIM_ONLY_PUSH_REFUSED", req["error"], flush=True)
            else:
                SP.apply_root_velocity_step(robot.art, SP.push_vector(robot.truth()["yaw"], req["dir"], req["speed"]))
                print("SIM_ONLY_PUSH", json.dumps({**req, "sim_t": round(sim.t, 3)}), flush=True)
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
    if SUPERVISOR:                                                          # damp, wait until it settles, end the supervisor; the simulation keeps stepping meanwhile
        SV.shutdown_supervisor(SUPERVISOR["proc"], SUPERVISOR["link"], lambda: sim.advance(0.05))
        print("SIM_PHYSICS_SUPERVISOR_SUMMARY", json.dumps({k: v for k, v in SV.supervisor_summary(SUPERVISOR["dir"]).items()
                                                            if k in ("loop", "unsafe_writes", "counters", "state")}), flush=True)
    prof = sim.prof_snapshot()
    print(f"SIM_PHYSICS_PERF sim_s {sim.t:.0f} slipped_s {sim.slipped_s:.2f} lag_max_s {prof['lag_max']:.3f} lag_gt50ms {prof.get('lag_gt50ms', 0)}", flush=True)
    if trace:
        trace.save(Path(run_dir) / "truth_trace.npz")
    if state_log:
        print("SIM_PHYSICS_STATELOG", json.dumps(state_log.close()), flush=True)
    print("SIM_PHYSICS_DONE", flush=True)
    server.close()


SUPERVISOR: dict = {}              # --behaviour: proc, link, port, dir of the supervisor this process started
FAILED = False
try:
    main()
except Exception:
    print("SIM_PHYSICS_TRACEBACK", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    try:
        if SUPERVISOR:                                              # only what this process started: the supervisor group and the deploys it reported
            from humanoid_arc_bme.isaac import supervised as SV
            SV.stop_supervisor(SUPERVISOR["proc"])
            SV.kill_deploys(SUPERVISOR["link"].pids, SUPERVISOR["port"])
        if "bench" in globals() and hasattr(bench.deploy, "close"):
            bench.deploy.close()
    except Exception:  # noqa: BLE001
        pass
    app.close()
if FAILED:
    sys.exit(1)
