"""SONIC tracking a GET-UP reference from lying on the back (Isaac physics, real gear_sonic_deploy, keyboard driven through a pty).
New file; based on humanoid_arc_bme/scripts/isaac/ref_sim.py (unchanged). Differences: N trials per Kit (the deploy is restarted
per trial), the robot is placed lying with the reference's first-frame joints, two hold variants, Enter (planner IDLE) after the clip,
and a log of root pose + joints for tracking error and offline frame rendering.

  --hold-mode after_start : as ref_sim.py. Root held (in the air, z 0.16) through boot, `]`, released release_after s after `]`.
  --hold-mode init_done   : root hold released right after boot() (= 'Init Done' + 1 s); the robot lies on the floor under the deploy's
                            post-init joint hold for settle s, then `]`.
Then T (play) play_after s after `]`; Enter (planner on = IDLE stand) idle_after s after the clip's last frame; run ends idle_secs later.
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
ap.add_argument("--motion", required=True, help="folder that contains ONE motion folder")
ap.add_argument("--trials", type=int, default=5)
ap.add_argument("--hold-mode", choices=["after_start", "init_done", "both"], default="after_start")
ap.add_argument("--release-after", type=float, default=1.5)
ap.add_argument("--settle", type=float, default=2.0)
ap.add_argument("--play-after", type=float, default=3.0)
ap.add_argument("--idle-after", type=float, default=2.0, help="Enter this many s after the clip end (negative = before it; the deploy resets a finished clip to frame 0 = lying)")
ap.add_argument("--warmup", type=float, default=0.0, help="wall s of warm-up (one deploy boot, then killed) before trial 0")
ap.add_argument("--idle-secs", type=float, default=8.0)
ap.add_argument("--z0", type=float, default=0.16)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
os.environ["HAB_SONIC_INPUT"] = "keyboard"
os.environ["HAB_SONIC_MOTION"] = args.motion

ROOT = Path("/var/lib/sim-cache/work/humanoid_arc/humanoid_arc_bme")
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("getup_ref_sim", lidar=False)
R = math.sqrt(0.5)
BACK = (R, 0.0, -R, 0.0)
M2I = [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]


def main() -> dict:
    import numpy as np

    from humanoid_arc_bme.isaac.scenarios import Bench

    mdirs = [p for p in Path(args.motion).iterdir() if p.is_dir()]
    assert len(mdirs) == 1, mdirs
    jp = np.loadtxt(mdirs[0] / "joint_pos.csv", delimiter=",", skiprows=1)
    n_frames = len(jp)
    q_first = np.zeros(29)
    q_first[M2I] = jp[0]                                   # IsaacLab -> motor order
    rng = np.random.default_rng(args.seed)
    out = {"args": vars(args), "motion": mdirs[0].name, "n_frames": n_frames, "trials": []}
    bench = Bench(args.scene, "/tmp/getup_ref_sim_run", realtime=True, controller="sonic", role="physics", deploy_dir=args.deploy_dir,
                  deploy_ld=args.deploy_ld, defer_boot=True)
    sim, robot, deploy = bench.sim, bench.robot, bench.deploy
    art = robot.art
    clip_s = n_frames / 50.0
    cur = {"res": None, "t0": None}

    def sample(_s):
        if cur["t0"] is None or cur["res"] is None:
            return
        tr = robot.truth()
        q = art.get_joint_positions()[0]
        cur["res"]["log"].append({"t": round(sim.t - cur["t0"], 3), "pos": [round(v, 4) for v in tr["pos"]], "quat": [round(v, 5) for v in tr["quat"]],
                                  "tilt": round(tr["tilt_deg"], 2), "q": [round(float(v), 4) for v in q[robot.i_motor]]})

    sim.every(0.05, sample)
    if args.warmup > 0:                                     # handover_sim.py: the first deploy start in a process runs the sim at 0.15-0.3 real time
        art.set_world_poses(np.array([[4.4, 1.2, args.z0]]), np.array([BACK]))
        deploy.log = str(Path(deploy.log).with_name("deploy_warmup.log"))
        w0 = time.time()
        out["warmup_boot"] = deploy.boot()
        while time.time() - w0 < args.warmup:
            sim._wall0 = None
            sim.advance(0.5)
        print("WARMUP_DONE", round(time.time() - w0, 1), flush=True)
    for k in range(args.trials):
        mode = args.hold_mode if args.hold_mode != "both" else ("after_start" if k % 2 == 0 else "init_done")
        res: dict = {"trial": k, "log": [], "events": [], "hold_mode": mode}
        try:
            yaw = float(rng.uniform(-0.3, 0.3)) if k > 0 else 0.0  # small heading change per trial (the deploy aligns headings)
            qy = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
            w1, x1, y1, z1 = qy
            w2, x2, y2, z2 = BACK
            quat = (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)
            cur["res"], cur["t0"] = res, None
            if k > 0 or args.warmup > 0:
                if deploy.child is not None and deploy.child.poll() is None:
                    deploy.child.terminate()
                    deploy.child.wait(10)
                deploy.stop_requested, deploy.booted = False, False
                deploy._release_on_cmd, deploy._release_t = False, None
                deploy.log = str(Path(deploy.log).with_name(f"deploy_trial{k}.log"))
            art.set_world_poses(np.array([[4.4, 1.2, args.z0]]), np.array([quat]))
            art.set_velocities(np.zeros((1, 6)))
            qd = np.zeros(len(robot.dof_names))
            qd[robot.i_motor] = q_first
            art.set_joint_positions(qd[None])
            art.set_joint_velocities(np.zeros((1, len(qd))))
            res["yaw0"] = yaw
            t0 = [None]
            res["boot"] = deploy.boot()
            if mode == "init_done":
                deploy.holding = False
                t0[0] = sim.t
                cur["t0"] = t0[0]
                res["events"].append(("hold_released", 0.0))
                sim.advance(args.settle)
                t_start = sim.t - t0[0]
            else:
                sim.advance(1.0)
                t0[0] = sim.t
                cur["t0"] = t0[0]
                t_start = 0.0
            deploy.press("]")
            res["events"].append(("start_key", round(t_start, 2)))
            t_play = None
            t_idle = None
            released = mode == "init_done"
            t_end = t_start + args.play_after + clip_s + args.idle_after + args.idle_secs
            while sim.t - t0[0] < t_end:
                sim.advance(0.05)
                now = sim.t - t0[0]
                if not released and now >= t_start + args.release_after:
                    deploy.holding = False
                    released = True
                    res["events"].append(("hold_released", round(now, 2)))
                if t_play is None and now >= t_start + args.play_after:
                    deploy.press("t")
                    t_play = now
                    res["events"].append(("play_key", round(now, 2)))
                if t_play is not None and t_idle is None and now >= t_play + clip_s + args.idle_after:
                    deploy.press("\n")
                    t_idle = now
                    res["events"].append(("enter_planner_key", round(now, 2)))
                if not deploy.running:
                    res["events"].append(("deploy_exited", round(now, 2)))
                    break
            res["t_play"], res["t_idle"], res["clip_s"] = t_play, t_idle, clip_s
            tr = robot.truth()
            res["final"] = {"z": tr["pos"][2], "tilt": tr["tilt_deg"], "fallen": tr["fallen"]}
            try:
                res["deploy_log_tail"] = Path(deploy.log).read_text(errors="replace")[-2500:]
            except Exception:  # noqa: BLE001
                pass
            cur["t0"] = None
        except Exception:  # noqa: BLE001
            res["error"] = traceback.format_exc()
        out["trials"].append(res)
        Path(args.out).write_text(json.dumps(out, default=str))
        print("TRIAL_DONE", k, json.dumps({kk: v for kk, v in res.items() if kk not in ("log", "deploy_log_tail")}, default=str), flush=True)
        if "error" in res:
            break
    return out


try:
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    r = main()
    print("GETUP_REF_SIM_DONE", flush=True)
except Exception:
    print("GETUP_REF_SIM_TRACE", traceback.format_exc(), flush=True)
finally:
    app.close()
