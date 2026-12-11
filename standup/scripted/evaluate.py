"""Full get-up in MuJoCo: lying on the back -> keyframe trajectory -> balance hold at SONIC's default pose.

The trajectory comes from a 50 Hz npz (make_traj.py output: q_ref [T,29], gain [T,29], bal [T] 0/1, com_b [T,3],
e_ref [T,2]) and is played exactly as the robot player does (player_core.Player), so this tests the deployed logic.

python evaluate.py --traj traj/getup_v1.npz --trials 50 --seed 0 [--hold 3] [--frames frames/x.png] [--nominal]
Success (task definition): in the last 3 s of the hold, pelvis z >= 0.73 m, tilt < 10 deg, at the end every joint
speed < 0.5 rad/s (all three for the whole 3 s window except the speed, which is checked over the last 0.5 s).
"""
import argparse
import json
import math
import time

import numpy as np

from gsim import Sim, Camera, render_sheet, EFF, KP0, KD0
from opt_stage import sample_cond
from player_core import Player, load_traj


# runner/getup_runner.py VELOCITY (motor speed limits, rad/s); the runner faults at |dq| > 0.9 x this
VEL_LIM = np.array([20., 20., 32., 20., 37., 37., 20., 20., 32., 20., 37., 37., 32., 37., 37., 37., 37., 37., 37., 37., 22.,
                    22., 37., 37., 37., 37., 37., 22., 22.])


def episode(traj, cond, hold, frames=None, frame_dt=0.5, yaw=None, log_all=False):
    sim = Sim(cond["rand"])
    rng = np.random.default_rng(cond["seed"])
    sim.reset_lying(rng, joint_noise=cond["noise"], yaw=yaw)
    pl = Player(traj)
    cam = Camera(sim.m) if frames else None
    shots = []
    T = traj["t_end"] * (1 + int(traj.get("retry_max", 0))) + hold   # upper bound; ends `hold` s after the plan ends
    n = int(round(T / 0.02))
    t_done = None
    log = {"z": [], "tilt": [], "jvmax": [], "fmax": [], "fbody": [], "taufrac": [], "phase": []}
    pl.start(sim.q(), 0.0)
    peak_tau = np.zeros(29)
    vel_ratio = 0.0
    for i in range(n):
        t = i * 0.02
        q, dq = sim.q(), sim.dq()
        cmd = pl.step(t, q, dq, sim.d.qpos[3:7].copy(), sim.gyro())
        if cmd["abort"]:
            log["abort"] = cmd["abort"]
            break
        # the player sends absolute kp/kd; the simulated motor applies them with its own (randomised) error
        st = sim.step(cmd["q"], gain=cmd["kp"] / KP0, dgain=cmd["kd"] / KD0)
        peak_tau = np.maximum(peak_tau, np.abs(sim.tau))
        vel_ratio = max(vel_ratio, float(np.max(np.abs(sim.dq()) / VEL_LIM)))  # runner faults at 0.9
        log["z"].append(sim.pelvis_z())
        log["tilt"].append(sim.tilt_deg())
        log["jvmax"].append(float(np.abs(sim.dq()).max()))
        log["fmax"].append(st["fmax"])
        log["fbody"].append(st["fbody"])
        log["taufrac"].append(st["taufrac"])
        log["phase"].append(cmd["phase"])
        log.setdefault("row", []).append(cmd["row"])
        if cam and (i % int(frame_dt / 0.02) == 0 or i == n - 1):
            shots.append((cam.shot(sim), f"t={t:.1f} z={sim.pelvis_z():.2f} {cmd['phase']}"))
        if cmd["done"] and t_done is None:
            t_done = t
        if t_done is not None and t >= t_done + hold - 1e-9:
            n = i + 1
            break
    z, tilt, jv = (np.array(log[k]) for k in ("z", "tilt", "jvmax"))
    k3 = int(3.0 / 0.02)
    ok = bool(len(z) == n and (z[-k3:] >= 0.73).all() and (tilt[-k3:] < 10).all() and jv[-25:].max() < 0.5)
    res = {"ok": ok, "z_end": round(float(z[-1]), 3), "tilt_end": round(float(tilt[-1]), 1),
           "z_min_last3s": round(float(z[-k3:].min()), 3), "tilt_max_last3s": round(float(tilt[-k3:].max()), 1),
           "jv_end": round(float(jv[-25:].max()), 2), "fmax": round(float(max(log["fmax"]))),
           "taufrac_p99": round(float(np.percentile(log["taufrac"], 99)), 2),
           "peak_tau_frac": np.round(peak_tau / EFF, 2).tolist(), "abort": log.get("abort"), "retries": pl.retries, "vel_ratio_max": round(vel_ratio, 2),
           "t_total": round(len(z) * 0.02, 1)}
    if log_all:
        res["log"] = log
    return res, shots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hold", type=float, default=5.0)
    ap.add_argument("--frames")
    ap.add_argument("--nominal", action="store_true", help="first trial without randomisation")
    ap.add_argument("--out")
    ap.add_argument("--hand-friction", type=float, help="hands/wrists friction at least this (rubber gloves/pads)")
    a = ap.parse_args()
    traj = load_traj(a.traj)
    rng = np.random.default_rng(a.seed)
    res = []
    t0 = time.time()
    for k in range(a.trials):
        c = sample_cond(rng, nominal=(a.nominal and k == 0))
        if a.hand_friction is not None:
            c["rand"]["hand_friction"] = a.hand_friction
        c_yaw = float(rng.uniform(-math.pi, math.pi))
        r, shots = episode(traj, c, a.hold, frames=a.frames if k == 0 else None, yaw=c_yaw)
        if shots:
            render_sheet(shots, a.frames)
        r["cond"] = {"friction": round(c["rand"].get("friction", 1.0), 2), "dmass": round(c["rand"].get("dmass", 0.0), 2),
                     "delay_steps": c["rand"].get("delay_steps", 0)}
        res.append(r)
        print(json.dumps({k2: v for k2, v in r.items() if k2 != "peak_tau_frac"}), flush=True)
    n_ok = sum(r["ok"] for r in res)
    peak = np.max([r["peak_tau_frac"] for r in res], axis=0)
    summ = {"summary": True, "traj": a.traj, "trials": a.trials, "seed": a.seed, "ok": n_ok, "rate": round(n_ok / a.trials, 3),
            "fmax_median": float(np.median([r["fmax"] for r in res])), "fmax_max": float(max(r["fmax"] for r in res)),
            "peak_tau_frac_max_per_joint": np.round(peak, 2).tolist(), "cpu_s": round(time.time() - t0)}
    print(json.dumps(summ), flush=True)
    if a.out:
        json.dump({"summary": summ, "trials": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
