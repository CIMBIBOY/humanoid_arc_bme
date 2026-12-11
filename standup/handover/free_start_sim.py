"""Hand-over test, task 1: the real SONIC deploy is STARTED while the robot stands FREE (no root hold, no elastic band at any time).

Per trial (one Kit process, N trials, the deploy restarted for each):
  1. The robot is placed standing in the variant's pose (feet flat on the floor, root free) and a stand-in for the get-up controller
     ("holder") commands a joint PD hold at that pose with SONIC's own kp/kd (or nothing with --holder none) for --settle s.
  2. The deploy is spawned. The holder keeps commanding until the deploy's FIRST rt/lowcmd arrives, then stops at once (best case:
     a get-up process that watches rt/lowcmd and goes quiet when another publisher appears). The variant's perturbation is applied then.
  3. The deploy runs its INIT ramp (3 s) and its WAIT_FOR_CONTROL hold; --wait s after 'Init Done' the start message is sent and the
     planner gets IDLE (stand in place) at 20 Hz for --stand s.
Logged at 20 Hz: pelvis height, tilt, joints; events (spawn, first deploy command, Init Done, start). Truth from the simulator.

Variants (--variant): default (SONIC default angles), knee (knees +0.1 rad, hip and ankle pitch -0.05 rad each: feet stay flat),
lean (body pitched 3 deg forward about the ankles: root pitch +3 deg, ankle pitch -3 deg), vel (default pose, joint velocities of
+-0.2 rad/s, random signs, put on all 29 motors at the hand-over instant). --scale multiplies the variant's offset (to find the limit).

    free_start_sim.py --scene S --deploy-dir D --deploy-ld L --out result.json --variant default --n 5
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
for a in ("--scene", "--deploy-dir", "--deploy-ld", "--out"):
    ap.add_argument(a, required=True)
ap.add_argument("--variant", default="default", choices=["default", "knee", "lean", "vel"])
ap.add_argument("--scale", type=float, default=1.0, help="multiplies the variant's offset")
ap.add_argument("--n", type=int, default=5)
ap.add_argument("--holder", default="pd", choices=["pd", "none"], help="pd: joint PD hold at the pose with SONIC gains until the deploy's first command")
ap.add_argument("--settle", type=float, default=1.0, help="seconds of holder alone before the deploy is spawned")
ap.add_argument("--pin", default="first_cmd", choices=["none", "first_cmd", "init_done", "start1"],
                help="root pinned kinematically (stand-in for a get-up policy that balances, or a person/gantry) UNTIL: none = never pinned, "
                     "first_cmd = the deploy's first rt/lowcmd, init_done = 'Init Done', start1 = 1 s after the start message")
ap.add_argument("--start-at", default="init_done", choices=["first_cmd", "init_done"], help="start message: at the first deploy command or --wait s after Init Done")
ap.add_argument("--wait", type=float, default=2.0, help="seconds after 'Init Done' before the start message")
ap.add_argument("--stand", type=float, default=10.0, help="seconds of IDLE (stand in place) after the start message")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--ramp", type=float, default=0.0, help="patched deploy only: SONIC_STANDING_START_RAMP_S (0 = unset, stock ramp)")
ap.add_argument("--stop-at", type=float, default=0.0, help="seconds after start: send the deploy's stop command (= the 'O' damping) to a standing robot")
args = ap.parse_args()
if args.ramp > 0:
    os.environ["SONIC_STANDING_START_RAMP_S"] = str(args.ramp)

ROOT = Path("/var/lib/sim-cache/work/humanoid_arc/humanoid_arc_bme")
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("handover_free", lidar=False)
X0, Y0 = 4.4, 1.2

# gear_sonic_deploy policy_parameters.hpp: stiffness = armature * (2 pi 10 Hz)^2, damping = 2 * 2 * armature * (2 pi 10 Hz); ankles/waist roll+pitch x2
_W = 10 * 2.0 * 3.1415926535
_ARM = {"5020": 0.003609725, "7520_14": 0.010177520, "7520_22": 0.025101925, "4010": 0.00425}
_TYPES = (["7520_22", "7520_22", "7520_14", "7520_22", "5020", "5020"] * 2 + ["7520_14", "5020", "5020"]
          + ["5020", "5020", "5020", "5020", "5020", "4010", "4010"] * 2)
_X2 = {4, 5, 10, 11, 13, 14}
SONIC_KP = [(2.0 if i in _X2 else 1.0) * _ARM[t] * _W * _W for i, t in enumerate(_TYPES)]
SONIC_KD = [(2.0 if i in _X2 else 1.0) * 4.0 * _ARM[t] * _W for i, t in enumerate(_TYPES)]


def variant_pose(name: str, scale: float):
    """(29 motor angles, root pitch rad) of the variant."""
    import numpy as np

    from humanoid_arc_bme.isaac.sonic import SONIC_DEFAULT
    q = np.array(SONIC_DEFAULT, float).copy()
    pitch = 0.0
    if name == "knee":
        for k, h, a in ((3, 0, 4), (9, 6, 10)):
            q[k] += 0.1 * scale
            q[h] -= 0.05 * scale
            q[a] -= 0.05 * scale
    elif name == "lean":
        pitch = math.radians(3.0) * scale
        q[4] -= pitch
        q[10] -= pitch
    return q, pitch


def root_height(q, pitch: float) -> float:
    """Pelvis z that puts the lower ankle where it is in SONIC's measured stance (pelvis 0.788 at the default angles), + 5 mm."""
    import numpy as np

    from humanoid_arc_bme.isaac.sonic import SONIC_DEFAULT, STAND_HEIGHT_M
    from humanoid_arc_bme.onboard.g1_layout import MOTOR_JOINTS
    from humanoid_arc_bme.onboard.nav.footprint_guard import link_pose
    R = np.array([[math.cos(pitch), 0, math.sin(pitch)], [0, 1, 0], [-math.sin(pitch), 0, math.cos(pitch)]])

    def ankle_z(qq, RR):
        j = dict(zip(MOTOR_JOINTS, [float(v) for v in qq]))
        return min(float((RR @ link_pose(f"{s}_ankle_roll_link", j)[1])[2]) for s in ("left", "right"))
    h_ankle = 0.792 + ankle_z(np.zeros(29), np.eye(3))      # all joints zero: pelvis 0.792 m (runner FK, asset spawn 0.793); default angles -> 0.757
    # (until 01:40 2026-12-11 this used 0.788 AT the default angles: placements 3.1 cm too high, the robot dropped ~3 cm at release)
    return h_ankle - ankle_z(q, R) + 0.005


def main() -> dict:
    import numpy as np

    from humanoid_arc_bme.isaac.lowlevel import LowCmd
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.onboard.runtime.groot_controller import MODE_IDLE, build_command_message, build_planner_message

    bench = Bench(args.scene, "/tmp/handover_free_run", realtime=True, controller="sonic", role="physics", deploy_dir=args.deploy_dir,
                  deploy_ld=args.deploy_ld, defer_boot=True)
    sim, robot, deploy, link = bench.sim, bench.robot, bench.deploy, bench.link
    art = robot.art
    rng = np.random.default_rng(args.seed)
    kp, kd = np.array(SONIC_KP), np.array(SONIC_KD)
    q_pose, pitch = variant_pose(args.variant, args.scale)
    z_root = root_height(q_pose, pitch)

    st = {"phase": "holder", "ref": None, "t_first": None, "perturb": None, "pin": None}

    def pin_step(_s):
        if st["pin"] is not None:
            art.set_world_poses(*st["pin"])
            art.set_velocities(np.zeros((1, 6)))
    sim.every(sim.dt, pin_step)
    orig_read = link.read_cmd

    def read_cmd():
        c = orig_read()
        if st["phase"] == "holder":
            if st["ref"] is not None and c is not None and c is not st["ref"]:
                st["phase"], st["t_first"] = "deploy", sim.t                 # the deploy's first command: the holder stops now
                if args.pin == "first_cmd":
                    st["pin"] = None
                if st["perturb"] is not None:
                    art.set_joint_velocities(st["perturb"][None])
                return c
            if args.holder == "none":
                return None
            return LowCmd(q_pose.copy(), np.zeros(29), np.zeros(29), kp, kd, None, sim.t)
        return c
    link.read_cmd = read_cmd

    trials = []
    deploy_ok = 0
    for k in range(args.n):
        # ---- stop the previous deploy, place the robot
        if deploy.child is not None and deploy.child.poll() is None:
            deploy.child.terminate()
            try:
                deploy.child.wait(5)
            except Exception:  # noqa: BLE001
                deploy.child.kill()
        deploy.holding = False
        st.update(phase="holder", ref=None, t_first=None)
        quat = np.array([[math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0]])
        art.set_world_poses(np.array([[X0, Y0, z_root]]), quat)
        st["pin"] = None if args.pin == "none" else (np.array([[X0, Y0, z_root - 0.005]]), quat)
        art.set_velocities(np.zeros((1, 6)))
        qa = np.zeros(len(robot.dof_names))
        qa[robot.i_motor] = q_pose
        art.set_joint_positions(qa[None])
        art.set_joint_velocities(np.zeros((1, len(qa))))
        if args.variant == "vel":
            v = np.zeros(len(robot.dof_names))
            v[robot.i_motor] = 0.2 * args.scale * rng.choice([-1.0, 1.0], size=29)
            st["perturb"] = v
        else:
            st["perturb"] = None
        tr = {"k": k, "log": [], "events": {}}
        t_place = sim.t

        def sample(_s, tr=tr, t_place=t_place):
            t = robot.truth()
            q = art.get_joint_positions()[0]
            tr["log"].append({"t": round(sim.t - t_place, 3), "z": round(t["pos"][2], 4), "tilt": round(t["tilt_deg"], 2), "ph": st["phase"],
                              "x": round(t["pos"][0], 3), "y": round(t["pos"][1], 3), "q": [round(float(v), 3) for v in q[robot.i_motor]]})
        entry = (max(1, round(0.05 / sim.dt)), sample)
        sim._every.append(entry)
        sim.advance(args.settle)
        tr["events"]["settled"] = round(sim.t - t_place, 3)
        tr["after_settle"] = {"z": tr["log"][-1]["z"], "tilt": tr["log"][-1]["tilt"]}
        # ---- spawn the deploy (no root hold)
        st["ref"] = link._cmd if hasattr(link, "_cmd") else orig_read()
        if st["ref"] is None:
            st["ref"] = object()
        log_path = f"/tmp/handover_free_run.k{k}.deploy.log"
        deploy.log = log_path
        deploy._spawn()
        tr["events"]["spawn"] = round(sim.t - t_place, 3)
        w0 = time.time()
        init_done = None
        started = False
        w_first = None
        while time.time() - w0 < 240:
            if st["phase"] == "holder":
                sim._wall0 = None                                            # no catch-up sprint after a load stall (the deploy runs on wall time)
            sim.advance(0.1)
            if st["t_first"] is not None and "first_cmd" not in tr["events"]:
                tr["events"]["first_cmd"] = round(st["t_first"] - t_place, 3)
                w_first = time.time()
                if args.start_at == "first_cmd":
                    deploy.on_message(build_command_message(True, False, True), sim.t)
                    tr["events"]["start"] = round(sim.t - t_place, 3)
                    started = True
            if started:
                deploy.on_message(build_planner_message(MODE_IDLE, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -1.0, -1.0), sim.t)
            if deploy.child.poll() is not None:
                tr["events"]["deploy_exit"] = round(sim.t - t_place, 3)
                break
            if "Init Done" in Path(log_path).read_text(errors="replace"):
                init_done = sim.t
                tr["events"]["init_done"] = round(sim.t - t_place, 3)
                tr["events"]["wall_first_to_init_done"] = None if w_first is None else round(time.time() - w_first, 2)
                if args.pin == "init_done":
                    st["pin"] = None
                break
        if init_done is not None:
            if not started:
                sim.advance(args.wait)
            fallen_before = robot.truth()["fallen"]
            if not started:
                deploy.on_message(build_command_message(True, False, True), sim.t)
                tr["events"]["start"] = round(sim.t - t_place, 3)
            t_s = sim.t
            while sim.t - t_s < args.stand:
                if args.stop_at > 0 and "stop" not in tr["events"] and sim.t - t_s >= args.stop_at:
                    deploy.on_message(build_command_message(False, True, True), sim.t)
                    tr["events"]["stop"] = round(sim.t - t_place, 3)
                if args.pin == "start1" and st["pin"] is not None and sim.t - t_s >= 1.0:
                    st["pin"] = None
                    tr["events"]["pin_off"] = round(sim.t - t_place, 3)
                deploy.on_message(build_planner_message(MODE_IDLE, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -1.0, -1.0), sim.t)
                sim.advance(0.05)
                if fallen_before and sim.t - t_s > 2.0:
                    break
            deploy_ok += 1
        sim._every.remove(entry)
        st["pin"] = None
        tr["rtf"] = round(sim.rtf(), 2)
        tr["max_step_gap_s"] = round(deploy.max_gap_s, 3)
        L = tr["log"]
        t_first = tr["events"].get("first_cmd")
        post = [r for r in L if t_first is not None and r["t"] >= t_first]
        tr["summary"] = {"after_settle": tr["after_settle"], "events": tr["events"],
                         "min_z_after_first_cmd": min((r["z"] for r in post), default=None),
                         "max_tilt_after_first_cmd": max((r["tilt"] for r in post), default=None),
                         "fall_t": next((round(r["t"] - t_first, 2) for r in post if r["z"] < 0.45 or r["tilt"] > 45), None),
                         "final": {"z": L[-1]["z"], "tilt": L[-1]["tilt"]}}
        tr["summary"]["survived"] = tr["summary"]["fall_t"] is None and "start" in tr["events"]
        ev = tr["events"]
        tr["summary"]["valid"] = ("init_done" in ev and ev.get("wall_first_to_init_done") is not None
                                  and abs((ev["init_done"] - ev["first_cmd"]) - ev["wall_first_to_init_done"]) < 0.25)
        try:
            tr["deploy_log_tail"] = Path(log_path).read_text(errors="replace")[-1200:]
        except Exception:  # noqa: BLE001
            pass
        print("HANDOVER_TRIAL", args.variant, args.scale, k, json.dumps(tr["summary"]), flush=True)
        trials.append(tr)
    return {"args": vars(args), "z_root": z_root, "q_pose": [float(v) for v in q_pose], "pitch": pitch, "trials": trials,
            "survived": sum(t["summary"]["survived"] for t in trials), "n": len(trials)}


try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, default=str))
    print("HANDOVER_DONE", args.variant, args.scale, f"{r['survived']}/{r['n']} survived", flush=True)
except Exception:
    print("HANDOVER_TRACE", traceback.format_exc(), flush=True)
finally:
    app.close()
