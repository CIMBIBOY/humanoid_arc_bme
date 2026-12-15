"""SONIC variant of the gate: the controller process is NVIDIA's real gear_sonic_deploy (see --deploy-dir), not the stand-in.

Gate WP3 over the real interfaces: the simulated G1 in Isaac, the controller in ANOTHER process, DDS and ZMQ on loopback.

    python.sh scripts/isaac/g1_dds_gate.py --out result.json --python <interpreter with cyclonedds, unitree_sdk2py, torch, zmq>

Isaac publishes rt/lowstate and applies rt/lowcmd (DdsLink, simulated time paced to wall-clock time); the deploy stand-in runs as a
child process at its own 50 Hz; the stack's GrootPlannerController publishes planner messages on a real ZMQ PUB socket. The child is
started and killed by PID. Phases: connect, stand, walk, stop, sender silent (planner timeout), stop-control (the controller exits).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--python", default=sys.executable, help="interpreter for the stand-in process")
ap.add_argument("--speed", type=float, default=0.2)
ap.add_argument("--deploy-dir", required=True, help="gear_sonic_deploy folder (binary in target/release, models in policy/ and planner/)")
ap.add_argument("--deploy-ld", default="", help="LD_LIBRARY_PATH for the deploy process only")
ap.add_argument("--stall-ms", type=float, default=0.0, help="test: stall the simulation this long (wall) every --stall-every s of simulated time, as a sensor render does")
ap.add_argument("--stall-every", type=float, default=0.17)
ap.add_argument("--first-cmd-wait", type=float, default=150.0)
args, _ = ap.parse_known_args()

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("g1_dds_gate")

import numpy as np  # noqa: E402


# gear_sonic_deploy policy_parameters.hpp default_angles (motor order of the G1: legs, waist, left arm, right arm)
SONIC_DEFAULT = np.array([-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0,
                          0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0])


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> dict:
    from isaacsim.core.api import World

    from humanoid_arc_bme.isaac import dds, g1_model
    from humanoid_arc_bme.isaac.rates import PHYSICS_HZ, STACK_HZ
    from humanoid_arc_bme.isaac.robot import SimG1
    from humanoid_arc_bme.isaac.sim import G1Sim
    from humanoid_arc_bme.onboard.api.safety import load_limits
    from humanoid_arc_bme.onboard.paths import DEFAULT_LIMITS
    from humanoid_arc_bme.onboard.runtime.groot_controller import GrootPlannerController, ZmqPubTransport, build_command_message
    from humanoid_arc_bme.robots.assets import G1_29DOF_USD

    world = World(physics_dt=1.0 / PHYSICS_HZ, rendering_dt=1.0 / PHYSICS_HZ, stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane(static_friction=1.0, dynamic_friction=1.0, restitution=0.0)
    robot = SimG1(str(G1_29DOF_USD))
    world.reset()
    robot.start()
    q_init = np.zeros(len(robot.dof_names))
    q_init[robot.i_motor] = SONIC_DEFAULT
    robot.art.set_joint_positions(q_init[None])
    robot.art.set_joint_velocities(np.zeros((1, len(robot.dof_names))))
    domain, port = dds.pick_domain(), free_port()
    link = dds.DdsLink("sim", domain)
    sim = G1Sim(world, robot, link=link, controller=None, realtime=True)
    tx = ZmqPubTransport(f"tcp://127.0.0.1:{port}")
    ctrl = GrootPlannerController(tx, enabled=True, threaded=False, clock=lambda: sim.t, limits=load_limits(DEFAULT_LIMITS), start_control=True)
    dd = Path(args.deploy_dir)
    child = subprocess.Popen([str(dd / "target/release/g1_deploy_onnx_ref"), "lo", "policy/release/model_decoder.onnx", "reference/example/",
                              "--obs-config", "policy/release/observation_config.yaml", "--encoder-file", "policy/release/model_encoder.onnx",
                              "--planner-file", "planner/target_vel/V2/planner_sonic.onnx", "--input-type", "zmq_manager", "--output-type", "all",
                              "--zmq-host", "127.0.0.1", "--zmq-port", str(port), "--disable-crc-check"],
                             cwd=str(dd), stdout=open(args.out + ".deploy.log", "w"), stderr=subprocess.STDOUT, text=True,
                             env={**{k: v for k, v in os.environ.items() if k not in ("HUMANOID_ARC_DDS_PATHS", "PYTHONHOME", "PYTHONPATH", "LD_PRELOAD")},
                                  "HUMANOID_ARC_DDS_DOMAIN": str(domain), "LD_LIBRARY_PATH": args.deploy_ld})   # the deploy keeps the caller's LD_LIBRARY_PATH (TensorRT, CUDA, ONNX Runtime)
    res = {"domain": domain, "zmq_port": port, "child_pid": child.pid, "phases": {}}
    want = {"cmd": (0.0, 0.0, 0.0), "send": True}
    lat, last_pub = [], [0.0]
    trace = []
    fine = []
    hold = [True]
    arm_t = [None]

    def tick(s):
        if want["send"]:
            ctrl.step(s.t, 1.0 / STACK_HZ, None, want["cmd"])

    def run(seconds):
        prev = sim._last_cmd
        for _ in range(round(seconds * PHYSICS_HZ)):
            if hold[0]:                                                       # kinematic hold while the deploy initialises (as NVIDIA's elastic band)
                robot.art.set_world_poses(np.array([[0.0, 0.0, 0.80]]), np.array([[1.0, 0.0, 0.0, 0.0]]))
                robot.art.set_velocities(np.zeros((1, 6)))
            if args.stall_ms > 0 and sim.n % round(args.stall_every * PHYSICS_HZ) == 0:
                time.sleep(args.stall_ms / 1e3)
            if sim.n % (PHYSICS_HZ // STACK_HZ) == 0:
                tick(sim)
            if sim.n % sim.decim == 0:
                last_pub[0] = time.perf_counter()
            sim.step()
            if arm_t[0] is not None and sim.t - arm_t[0] < 3.0 and sim.n % (PHYSICS_HZ // 20) == 0 and sim._last_cmd is not None:
                qm = robot.art.get_joint_positions()[0][robot.i_motor]
                tr2 = robot.truth()
                c2 = sim._last_cmd
                fine.append({"t": round(sim.t - arm_t[0], 2), "z": round(float(tr2["pos"][2]), 3),
                             "q": [round(float(qm[i]), 3) for i in (0, 3, 4, 6, 9, 10, 13, 14)],
                             "qt": [round(float(c2.q[i]), 3) for i in (0, 3, 4, 6, 9, 10, 13, 14)]})
            if sim.n % (PHYSICS_HZ // 4) == 0:
                tr = robot.truth()
                c = sim._last_cmd
                trace.append((round(sim.t, 2), round(float(tr["pos"][2]), 3), round(float(tr["pos"][0]), 2), bool(tr["fallen"]),
                              None if c is None else {"kp": [round(float(c.kp[i]), 1) for i in (0, 3, 4, 12)], "kd": [round(float(c.kd[i]), 2) for i in (0, 3, 4, 12)],
                                                      "qt": [round(float(c.q[i]), 3) for i in (0, 3, 4, 12)], "tau": [round(float(c.tau[i]), 1) for i in (0, 3, 4, 12)]}))
            if sim._last_cmd is not prev:                                     # a new rt/lowcmd arrived: time since the last state publish
                prev = sim._last_cmd
                lat.append(time.perf_counter() - last_pub[0])
        return robot.truth()

    try:
        t0 = time.time()
        while sim._last_cmd is None and time.time() - t0 < args.first_cmd_wait:              # wait for the controller process (model load, DDS discovery)
            run(0.1)
        res["phases"]["connect"] = {"first_lowcmd_after_s": round(time.time() - t0, 2), "robot_fell_while_waiting": robot.truth()["fallen"],
                                    "pass": sim._last_cmd is not None}
        if sim._last_cmd is None:
            child.terminate()
            raise RuntimeError("no rt/lowcmd from the controller process; see " + args.out + ".deploy.log")
        t1 = time.time()                                                      # keep holding until the deploy has finished its own initialisation
        while time.time() - t1 < 90.0 and "Init Done" not in open(args.out + ".deploy.log").read():
            run(0.1)
        run(1.0)
        res["init_done_after_s"] = round(time.time() - t0, 2)
        hold[0] = False
        ctrl.on_arm(sim.t, None)
        arm_t[0] = sim.t
        a = run(2.0)
        b = run(5.0)
        res["phases"]["stand"] = {"pelvis_z": round(b["pos"][2], 3), "drift_m": round(math.dist(a["pos"][:2], b["pos"][:2]), 3), "pass": bool(not b["fallen"] and math.dist(a["pos"][:2], b["pos"][:2]) < 0.10)}
        want["cmd"] = (args.speed, 0.0, 0.0)
        run(2.0)
        b = robot.truth()
        c = run(5.0)
        v = math.dist(b["pos"][:2], c["pos"][:2]) / 5.0
        res["phases"]["walk"] = {"commanded": args.speed, "achieved": round(v, 3), "pass": bool(not c["fallen"] and 0.5 * args.speed <= v <= 1.5 * args.speed)}
        want["cmd"] = (0.0, 0.0, 0.0)
        a = robot.truth()
        b = run(2.0)
        res["phases"]["stop"] = {"distance_after_idle_m": round(math.dist(a["pos"][:2], b["pos"][:2]), 3), "pass": bool(not b["fallen"] and math.dist(a["pos"][:2], b["pos"][:2]) < 0.30)}
        want["cmd"] = (args.speed, 0.0, 0.0)
        run(3.0)
        want["send"] = False                                                  # the planner publisher goes silent
        a = robot.truth()
        b = run(2.5)
        c = run(1.0)
        res["phases"]["timeout"] = {"distance_after_silence_m": round(math.dist(a["pos"][:2], b["pos"][:2]), 3),
                                    "still_moving_m_per_s": round(math.dist(b["pos"][:2], c["pos"][:2]), 3),
                                    "pass": bool(not c["fallen"] and math.dist(b["pos"][:2], c["pos"][:2]) < 0.05)}
        tx.send(build_command_message(False, True, True))                      # stop-control: the controller process must end
        t_exit, t_passive = None, None
        for k in range(60):
            run(0.05)
            if child.poll() is not None and t_exit is None:
                t_exit = (k + 1) * 0.05
            if robot.passive and t_passive is None:
                t_passive = (k + 1) * 0.05
        res["phases"]["exit"] = {"controller_process_ended_after_s": t_exit, "motors_passive_after_s": t_passive, "exit_code": child.poll(),
                                 "pass": bool(t_exit is not None and t_passive is not None)}
        la = np.array(lat) * 1e3
        res["lowstate_to_lowcmd_ms"] = {"n": int(la.size), "median": round(float(np.median(la)), 2), "p95": round(float(np.percentile(la, 95)), 2),
                                        "max": round(float(la.max()), 2)} if la.size else None
        res["trace_t_z_x_fallen"] = trace
        res["fine"] = fine
        res["rtf_physics"] = round(sim.rtf(), 2)
        res["sim_seconds"] = round(sim.t, 1)
        res["crc_errors"] = link.crc_errors
        res["sockets"] = dds.socket_report()["local"]
    finally:
        if child.poll() is None:
            child.terminate()                                                 # by PID: the process this script started
            try:
                child.wait(5)
            except subprocess.TimeoutExpired:
                child.kill()
        res["child_log_tail"] = open(args.out + ".deploy.log").read().splitlines()[-6:]
        tx.close()
        link.close()
    res["pass"] = all(p["pass"] for p in res["phases"].values())
    return res


FAILED = False
try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, indent=1))
    print("GATE_DONE", json.dumps(r), flush=True)
except Exception:
    print("GATE_TRACEBACK", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
