"""Stand / start / walk check of a whole-body controller in Isaac through the stack's planner interface (GrootPlannerController, min_walk_speed 0).
Physics only, house3 spawn room. Made for the Decoupled WBC (isaac/wbc.py); --controller sonic works too (deploy boot, root hold).

    python.sh scripts/isaac/wbc_walk_test.py --scene <dir> --deploy-dir <d> [--controller wbc] [--speeds 0.1,0.3,0.5] [--reps 3] --out r.json

Per start (teleport to the spawn pose, joints to the controller's start pose, controller restarted): stand `--stand-s`, record fallen / tilt /
pelvis z / xy transient. Per walk: start, stand 5 s (WBC: 2 s band), command (v, 0, 0) for min(10 s, max-dist / v), then 0 for 5 s (the facing stays 0: the controller's heading loop
holds the start heading, as SONIC's planner does). Metrics (definitions as scratch_exp/x4/wbc_mj.py): speed = forward displacement along the start
heading over the last 60 % of the walk / its duration; lateral drift per 3 m = lateral offset at the end of the walk / forward distance x 3; yaw drift at
the end of the walk; stop time = from the zero command until the pelvis xy speed (20 Hz samples) stays < 0.04 m/s for 0.5 s; stop distance =
pelvis xy travel after the zero command; max tilt over the run; fallen = pelvis z < 0.45 or tilt > 45 deg at any sample.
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
ap.add_argument("--deploy-ld", default=os.environ.get("LD_LIBRARY_PATH", ""))
ap.add_argument("--controller", choices=("sonic", "wbc"), default=os.environ.get("HUMANOID_ARC_CONTROLLER", "wbc"))
ap.add_argument("--speeds", default="0.1,0.3,0.5")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--starts", type=int, default=3)
ap.add_argument("--stand-s", type=float, default=20.0)
ap.add_argument("--walk-s", type=float, default=10.0)
ap.add_argument("--max-dist", type=float, default=2.0, help="walk at most this far (the spawn room has ~2.9 m free ahead; wbc_walk1 hit the wall at 2.07 m)")
ap.add_argument("--jitter", type=float, default=0.01, help="uniform start-joint jitter (rad) per start: the lockstep sim is deterministic, equal starts give equal runs")
ap.add_argument("--out", required=True)
args, _ = ap.parse_known_args()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("wbc_walk_test", lidar=False)


def main() -> dict:
    from types import SimpleNamespace

    import numpy as np

    from humanoid_arc_bme.isaac import g1_model
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.isaac.sonic import sonic_planner_controller_class
    from humanoid_arc_bme.onboard.api.safety import load_limits
    from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, MOTOR_JOINTS, RIGHT_HAND_JOINTS
    from humanoid_arc_bme.onboard.paths import DEFAULT_LIMITS
    from humanoid_arc_bme.onboard.runtime.groot_controller import GrootPlannerController

    sonic = args.controller == "sonic"
    bench = Bench(args.scene, "/tmp/wbc_walk_run", realtime=sonic, controller=args.controller, role="physics", deploy_dir=args.deploy_dir or None,
                  deploy_ld=args.deploy_ld, defer_boot=True)
    sim, robot, deploy = bench.sim, bench.robot, bench.deploy
    art = robot.art
    res = {"controller": args.controller, "boot": deploy.boot() if hasattr(deploy, "boot") else "lockstep (no boot)", "starts": [], "walks": [],
           "home": list(bench.home), "max_efforts": None}
    try:
        res["max_efforts"] = {n: round(float(v), 2) for n, v in zip(robot.dof_names, np.asarray(art.get_max_efforts())[0]) if n in MOTOR_JOINTS}
    except Exception as exc:  # noqa: BLE001
        res["max_efforts"] = f"{type(exc).__name__}: {exc}"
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

    ctrl = (sonic_planner_controller_class() if sonic else GrootPlannerController)(Tx(), enabled=True, threaded=False, clock=lambda: sim.t,
                                                                                    limits=load_limits(DEFAULT_LIMITS), start_control=True,
                                                                                    **({} if sonic else {"upper_body_order": "ours"}))   # WBC takes stack order
    dt = 0.05
    rng = np.random.default_rng(0)
    cmd = [(0.0, 0.0, 0.0)]
    trace: list = []
    diag: list = []                                                      # (t, controller cmd vx vy wz, policy) every tick (WBC only)

    def tick():
        ctrl.step(sim.t, dt, measured(), cmd[0])
        sim.advance(dt)
        tr = robot.truth()
        trace.append((sim.t, tr["pos"][0], tr["pos"][1], tr["pos"][2], tr["yaw"], tr["tilt_deg"], tr["fallen"]))
        if not sonic:
            diag.append((sim.t, *[float(v) for v in deploy.cmd], deploy.policy.last_policy))

    def run(seconds):
        for _ in range(round(seconds / dt)):
            tick()

    def start():
        x, y, yaw = bench.home
        art.set_world_poses(np.array([[x, y, g1_model.ROOT_HEIGHT]]), np.array([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]]))
        art.set_velocities(np.zeros((1, 6)))
        q0 = np.zeros(len(robot.dof_names))
        q0[robot.i_motor] = bench.start_pose + rng.uniform(-args.jitter, args.jitter, len(bench.start_pose))
        art.set_joint_positions(q0[None])
        art.set_joint_velocities(np.zeros((1, len(q0))))
        if sonic and res["starts"]:
            deploy.reboot()
        elif not sonic:
            deploy.restart()
        cmd[0] = (0.0, 0.0, 0.0)
        ctrl.on_arm(sim.t, None)
        trace.clear()
        diag.clear()

    # ---- starts + stand
    for i in range(args.starts):
        start()
        p0 = robot.truth()["pos"]
        run(args.stand_s if i == 0 else 5.0)
        a = np.array([r[:6] for r in trace], float)
        settle = a[a[:, 0] > a[0, 0] + 3.0]
        rec = {"i": i, "seconds": round(float(a[-1, 0] - a[0, 0]), 1), "fallen": bool(any(r[6] for r in trace)), "max_tilt_deg": round(float(a[:, 5].max()), 1),
               "transient_first3s_m": round(float(math.dist(p0[:2], settle[0, 1:3])), 3), "drift_after3s_m": round(float(math.dist(settle[0, 1:3], a[-1, 1:3])), 3),
               "pelvis_z_end": round(float(a[-1, 3]), 3), "pelvis_z_mean_after3s": round(float(settle[:, 3].mean()), 3), "tilt_end_deg": round(float(a[-1, 5]), 2)}
        if i == 0 and not sonic:
            q = np.asarray(art.get_joint_positions()[0], float)[robot.i_motor]
            from humanoid_arc_bme.isaac.wbc import MOTOR_KP, REST_ARMS
            rec["arm_q_minus_rest_rad"] = [round(float(v), 4) for v in (q[15:] - REST_ARMS)]
            rec["arm_pd_torque_nm"] = [round(float(v), 3) for v in MOTOR_KP[15:] * (REST_ARMS - q[15:])]
            try:
                g = np.asarray(art.get_generalized_gravity_forces(), float).reshape(-1)
                off = g.size - len(robot.dof_names)
                rec["gravity_forces_len"], rec["dofs"] = int(g.size), len(robot.dof_names)
                rec["arm_tau_g_nm"] = [round(float(v), 3) for v in g[off:][robot.i_motor][15:]]
            except Exception as exc:  # noqa: BLE001
                rec["arm_tau_g_nm"] = f"{type(exc).__name__}: {exc}"
            rec["status"] = deploy.status()
        res["starts"].append(rec)
        print("START", json.dumps(rec), flush=True)

    # ---- walks
    for v in [float(s) for s in args.speeds.split(",") if s]:
        for rep in range(args.reps):
            start()
            run(5.0)                                                     # WBC: 2 s band (root pinned, policy off) + 3 s standing
            t0 = sim.t
            x0, y0, yaw0 = trace[-1][1], trace[-1][2], trace[-1][4]
            fwd, left = np.array([math.cos(yaw0), math.sin(yaw0)]), np.array([-math.sin(yaw0), math.cos(yaw0)])
            cmd[0] = (v, 0.0, 0.0)
            walk_s = min(args.walk_s, args.max_dist / v)
            run(walk_s)
            t_stop = sim.t
            cmd[0] = (0.0, 0.0, 0.0)
            run(5.0)
            a = np.array([r[:6] for r in trace], float)
            rel = a[:, 1:3] - np.array([x0, y0])
            f, l = rel @ fwd, rel @ left
            w = (a[:, 0] > t0) & (a[:, 0] <= t_stop + 1e-9)
            late = w & (a[:, 0] > t0 + 0.4 * walk_s)                  # steady state: the last 60 % of the walk
            il = np.where(late)[0]
            speed = (f[il[-1]] - f[il[0]]) / (a[il[-1], 0] - a[il[0], 0])
            iw = np.where(w)[0][-1]
            s = np.where(a[:, 0] > t_stop - 1e-9)[0]
            vv = np.hypot(np.diff(a[s, 1]), np.diff(a[s, 2])) / np.diff(a[s, 0])
            n05 = round(0.5 / dt)
            stop_t = next((round(float(a[s[i], 0] - t_stop), 2) for i in range(len(vv) - n05 + 1) if np.all(vv[i:i + n05] < 0.04)), None)
            rec = {"vx_cmd": v, "rep": rep, "walk_s": round(walk_s, 2), "speed_mps": round(float(speed), 3), "ratio": round(float(speed / v), 2), "forward_m": round(float(f[iw]), 3),
                   "lateral_m": round(float(l[iw]), 3), "lateral_per_3m": round(float(l[iw] / f[iw] * 3), 3) if f[iw] > 0.3 else None,
                   "yaw_drift_deg": round(math.degrees(math.remainder(a[iw, 4] - yaw0, 2 * math.pi)), 1), "stop_time_s": stop_t,
                   "stop_dist_m": round(float(math.dist(a[s[0], 1:3], a[-1, 1:3])), 3), "max_tilt_deg": round(float(a[:, 5].max()), 1),
                   "fallen": bool(any(r[6] for r in trace))}
            if diag:
                ds = [d for d in diag if d[0] > t_stop - 1e-9]
                rec["stop_walk_policy_s"] = round(sum(d[4] == "walk" for d in ds) * dt, 2)
                rec["stop_cmd_samples"] = [[round(d[0] - t_stop, 2), round(d[1], 3), round(d[2], 3), round(d[3], 3), d[4]] for d in ds[::5]]
            res["walks"].append(rec)
            print("WALK", json.dumps(rec), flush=True)
    if hasattr(deploy, "status"):
        res["controller_status"] = deploy.status()
    return res


FAILED = False
try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, indent=1, default=str))
    print("WBC_WALK_DONE", flush=True)
except Exception:
    print("WBC_WALK_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
