"""Scripted keyframe get-up (first deliverable route), checked in MuJoCo physics.

Keyframes are joint targets for the 29 body joints (hardware order). Between keyframes the PD target is
interpolated with a smooth (cosine) blend; the same SONIC kp/kd, torque box and 50 Hz target rate as the policy.

    python.sh keyframe.py --frames frames/kf_try            # one supine run with a frame sheet
    python.sh keyframe.py --episodes 20 --seed 0            # randomised success rate
    python.sh keyframe.py --export onnx/keyframe_traj.csv   # 50 Hz target table for the robot-side player
"""
import argparse
import json
import math
import os
import sys

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mj_sim  # noqa: E402
from standup import robot_params as P  # noqa: E402

J = {n: i for i, n in enumerate(P.JOINTS)}


def pose(base=None, **kw):
    """Build a 29-vector. Keys: joint names without '_joint'; 'leg_x' / 'arm_x' set both sides
    (roll/yaw mirrored for the right side)."""
    q = np.array(P.LYING_ANGLES if base is None else base, float).copy()
    for k, v in kw.items():
        if k.startswith("leg_") or k.startswith("arm_"):
            part = k[4:]
            side = "hip_" if k.startswith("leg_") and part in ("pitch", "roll", "yaw") else ""
            if k.startswith("leg_"):
                names = [f"left_{side}{part}_joint", f"right_{side}{part}_joint"]
            else:
                names = [f"left_{part}_joint", f"right_{part}_joint"]
            mirror = -1.0 if ("roll" in part or "yaw" in part) else 1.0
            q[J[names[0]]] = v
            q[J[names[1]]] = mirror * v
        else:
            q[J[k + "_joint"]] = v
    return q


# (name, duration_s to reach it, pose)   -- tuned by looking at MuJoCo frames
D = list(P.DEFAULT_ANGLES)


def keyframes():
    k = []
    k.append(("lie", 0.0, pose()))
    k.append(("arms_prep", 0.6, pose(arm_shoulder_pitch=0.2, arm_shoulder_roll=0.25, arm_elbow=1.5)))
    k.append(("sit_up", 1.2, pose(leg_pitch=-1.4, leg_knee=0.0, arm_shoulder_pitch=1.3, arm_shoulder_roll=0.25, arm_elbow=1.5)))
    k.append(("hold_sit", 1.0, pose(leg_pitch=-1.4, leg_knee=0.0, arm_shoulder_pitch=1.3, arm_shoulder_roll=0.25, arm_elbow=1.5)))
    return k


def fix_keys(keys):
    """'waist_pitch_joint' style keys passed through pose(); normalise."""
    return keys


def target_table(keys, hold=3.0):
    dt = P.CONTROL_DT
    rows = [keys[0][2].copy()]
    for (_, _, q0), (_, dur, q1) in zip(keys[:-1], keys[1:]):
        n = max(1, int(round(dur / dt)))
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * i / n)
            rows.append(q0 + s * (q1 - q0))
    rows += [keys[-1][2].copy()] * int(round(hold / dt))
    return np.array(rows)


def run(table, sim, frames=None, every=10):
    log = {"z": [], "up": [], "jv": [], "legerr": [], "taumax_frac": []}
    tiles = []
    for i, tgt in enumerate(table):
        tgt = np.clip(tgt, sim.lo, sim.hi)
        sim.d.xfrc_applied[:] = 0
        for _ in range(sim.n_sub):
            sim._pd(tgt)
            mj_sim.mujoco.mj_step(sim.m, sim.d)
        log["z"].append(sim.pelvis_z())
        log["up"].append(sim.torso_up())
        log["jv"].append(float(np.abs(sim.d.qvel[sim.dadr]).mean()))
        log["legerr"].append(float(np.abs(sim.d.qpos[sim.qadr][:12] - sim.default[:12]).max()))
        log["taumax_frac"].append(float(np.max(np.abs(sim.tau) / sim.eff)))
        if frames and i % every == 0:
            os.makedirs(frames, exist_ok=True)
            p = f"{frames}/t{i * P.CONTROL_DT:05.2f}.png"
            mj_sim.render(sim, p)
            tiles.append(p)
    return log, tiles


def sheet(tiles, out, cols=8):
    from PIL import Image
    w, h = 240, 180
    rows = (len(tiles) + cols - 1) // cols
    c = Image.new("RGB", (w * cols, h * rows))
    for k, p in enumerate(tiles):
        c.paste(Image.open(p).resize((w, h)), (w * (k % cols), h * (k // cols)))
    c.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", default=None)
    ap.add_argument("--noise", type=float, default=0.15)
    ap.add_argument("--export", default=None)
    ap.add_argument("--print_z", action="store_true")
    a = ap.parse_args()
    keys = keyframes()
    table = target_table(keys)
    if a.export:
        np.savetxt(a.export, table, delimiter=",", fmt="%.5f", header=",".join(P.JOINTS))
        print("wrote", a.export, table.shape)
        return
    rng = np.random.default_rng(a.seed)
    res = []
    for ep in range(a.episodes):
        fr = rng.uniform(0.5, 1.1) if a.episodes > 1 else 0.8
        sim = mj_sim.Sim(floor_friction=fr)
        sim.reset_lying(rng, prone=False, joint_noise=a.noise if a.episodes > 1 else 0.0)
        log, tiles = run(table, sim, frames=a.frames if ep == 0 else None)
        ok, t_up, stay = mj_sim.judge(log)
        r = {"ep": ep, "friction": round(float(fr), 3), "success": ok, "t_up": t_up, "final_z": round(log["z"][-1], 3),
             "final_up": round(log["up"][-1], 3), "max_tau_frac": round(max(log["taumax_frac"]), 2),
             "final_legerr": round(log["legerr"][-1], 3)}
        res.append(r)
        print(json.dumps(r), flush=True)
        if a.print_z:
            t = 0.0
            for (nm, dur, _) in keys:
                t += dur
                i = min(int(t / P.CONTROL_DT), len(log["z"]) - 1)
                print(f"  {nm:10s} t={t:4.1f} z={log['z'][i]:.3f} up={log['up'][i]:.2f}")
        if tiles:
            sheet(tiles, f"{a.frames}/sheet.png")
    print(json.dumps({"summary": True, "episodes": len(res), "success": sum(r["success"] for r in res)}))


if __name__ == "__main__":
    main()
