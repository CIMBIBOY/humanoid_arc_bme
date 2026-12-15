"""getup_v8 -> SONIC reference-motion folder (gear_sonic_deploy reference/example/<motion>/ format).

The npz holds only 50 Hz joint TARGETS, no root pose. So the reference is taken from the nominal MuJoCo rollout of
getup_v8 through the real player (scripted/evaluate.py logic, scripted/gsim.py model = GR00T g1_29dof_with_hand.xml,
self-collision on, no randomisation, yaw 0): at every 20 ms tick we record the measured root pose and 29 joint angles.
joint_pos.csv  = measured joints in IsaacLab order (absolute angles, as in the example clips)
joint_vel.csv  = forward difference at 50 Hz (same as squat_001__A359: v[t] = (q[t+1]-q[t])*50, last row repeated)
body_pos.csv / body_quat.csv = MuJoCo world pose (xpos, xquat wxyz) of the 14 tracked bodies (metadata order)
body_lin_vel.csv / body_ang_vel.csv = the deploy's own ComputeGlobalVelocities (central diff + gaussian sigma 2)
Lead-in: LEAD_IN s of the first (lying) frame. Lead-out: the player's balance hold (LEAD_OUT s) after the plan end.

    python make_ref.py --check-squat         # convention check: FK of the squat clip's joint_pos vs its body_pos/quat
    python make_ref.py --out DIR/getup_v8_ref [--targets]   # --targets: joint_pos = the plan's targets instead of the rollout
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
SCR = HERE.parent / "scripted"
sys.path.insert(0, str(SCR))
import gsim  # noqa: E402
from gsim import Sim, KP0, KD0  # noqa: E402
from player_core import Player, load_traj  # noqa: E402
from opt_stage import sample_cond  # noqa: E402

DEPLOY = Path(os.environ.get("GR00T_WBC_DIR") or sys.exit("set GR00T_WBC_DIR to the GR00T-WholeBodyControl checkout")) / "gear_sonic_deploy"
SQUAT = DEPLOY / "reference/example/squat_001__A359"
# policy_parameters.hpp: mujoco_to_isaaclab[isaaclab_index] = mujoco (hardware) index
M2I = [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]
BODY_IDX = [0, 4, 10, 18, 5, 11, 19, 9, 16, 22, 28, 17, 23, 29]   # metadata "Body part indexes" (IsaacLab body order)


def body_names():
    """IsaacLab body index i>0 -> the child body of IsaacLab joint i-1 (fk.hpp: mj_idx = mujoco_to_isaaclab[i-1] + 1)."""
    out = []
    for i in BODY_IDX:
        out.append("pelvis" if i == 0 else gsim.JOINTS[M2I[i - 1]].replace("_joint", "_link"))
    return [n.replace("waist_pitch_link", "torso_link") for n in out]


BODIES = body_names()


def read_csv(p):
    return np.loadtxt(p, delimiter=",", skiprows=1)


def fk_frames(m, root_pos, root_quat, q_motor):
    """MuJoCo FK of each frame -> (T,14,3) xpos, (T,14,4) xquat for BODIES."""
    d = mujoco.MjData(m)
    qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in gsim.JOINTS])
    bid = [m.body(n).id for n in BODIES]
    P, Q = [], []
    for t in range(len(q_motor)):
        d.qpos[:3], d.qpos[3:7] = root_pos[t], root_quat[t]
        d.qpos[qadr] = q_motor[t]
        mujoco.mj_kinematics(m, d)
        P.append(d.xpos[bid].copy())
        Q.append(d.xquat[bid].copy())
    return np.array(P), np.array(Q)


def check_squat():
    m = gsim.build_model()
    jp = read_csv(SQUAT / "joint_pos.csv")
    bp = read_csv(SQUAT / "body_pos.csv").reshape(len(jp), 14, 3)
    bq = read_csv(SQUAT / "body_quat.csv").reshape(len(jp), 14, 4)
    q_motor = np.zeros_like(jp)
    q_motor[:, M2I] = jp                      # isaaclab column i -> motor M2I[i]
    P, Q = fk_frames(m, bp[:, 0], bq[:, 0], q_motor)
    dp = np.linalg.norm(P - bp, axis=2)
    dq = 2 * np.degrees(np.arccos(np.clip(np.abs(np.sum(Q * bq, axis=2)), 0, 1)))
    rep = {"bodies": BODIES, "pos_err_m_max_per_body": np.round(dp.max(0), 4).tolist(),
           "rot_err_deg_max_per_body": np.round(dq.max(0), 2).tolist(),
           "pos_err_m_max": round(float(dp.max()), 4), "rot_err_deg_max": round(float(dq.max()), 2),
           "joint_vel_is_forward_diff_err": float(np.abs((jp[1:] - jp[:-1]) * 50 - read_csv(SQUAT / "joint_vel.csv")[:-1]).max()),
           "squat_pelvis_z_first": float(bp[0, 0, 2]), "squat_knee_range": [float(jp[:, 9].min()), float(jp[:, 9].max())]}
    print(json.dumps(rep, indent=1))
    return rep


def rollout(traj_path, hold):
    traj = load_traj(traj_path)
    cond = sample_cond(np.random.default_rng(0), nominal=True)
    sim = Sim(cond["rand"])
    sim.reset_lying(np.random.default_rng(cond["seed"]), joint_noise=0.0, yaw=0.0)
    pl = Player(traj)
    pl.start(sim.q(), 0.0)
    rec = {"pos": [], "quat": [], "q": [], "tgt": [], "z": [], "tilt": []}
    t_done, i = None, 0
    while True:
        t = i * 0.02
        rec["pos"].append(sim.d.qpos[0:3].copy())
        rec["quat"].append(sim.d.qpos[3:7].copy())
        rec["q"].append(sim.q())
        cmd = pl.step(t, sim.q(), sim.dq(), sim.d.qpos[3:7].copy(), sim.gyro())
        if cmd["abort"]:
            raise RuntimeError(f"player aborted at {t:.2f}: {cmd['abort']}")
        rec["tgt"].append(np.asarray(cmd["q"]).copy())
        sim.step(cmd["q"], gain=cmd["kp"] / KP0, dgain=cmd["kd"] / KD0)
        rec["z"].append(sim.pelvis_z())
        rec["tilt"].append(sim.tilt_deg())
        if cmd["done"] and t_done is None:
            t_done = t
        if t_done is not None and t >= t_done + hold:
            break
        i += 1
    return {k: np.array(v) for k, v in rec.items()}, t_done, sim.m


def deploy_velocities(P, Q):
    """Copy of MotionSequence::ComputeGlobalVelocities (filter=True)."""
    T = len(P)
    lin, ang = np.zeros_like(P), np.zeros_like(P)
    for f in range(T):
        f0, f1 = max(f - 1, 0), min(T - 1, f + 1)
        dt = max(1, f1 - f0)
        lin[f] = (P[f1] - P[f0]) * 50 / dt
        q1, q0 = Q[f1], Q[max(0, f1 - 1)]
        for b in range(P.shape[1]):
            dq = np.zeros(4)
            c = q0[b] * np.array([1, -1, -1, -1])
            mujoco.mju_mulQuat(dq, q1[b], c)
            if dq[0] < 0:
                dq = -dq
            s = np.linalg.norm(dq[1:])
            angle = 2 * math.atan2(s, dq[0])
            axis = dq[1:] / s if s > 1e-12 else np.array([1.0, 0, 0])
            ang[f, b] = axis * angle * 50
    k = np.exp(-0.5 / 4.0 * np.arange(-8, 9) ** 2)
    k /= k.sum()
    def filt(x):
        out = np.zeros_like(x)
        for f in range(T):
            idx = np.clip(np.arange(f - 8, f + 9), 0, T - 1)
            out[f] = np.tensordot(k, x[idx], axes=1)
        return out
    return filt(lin), filt(ang)


def write_folder(out, jp, jv, P, Q, lin, ang, note):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    T = len(jp)
    def w(name, arr, header):
        np.savetxt(out / name, arr.reshape(T, -1), delimiter=",", header=",".join(header), comments="", fmt="%.6f")
    w("joint_pos.csv", jp, [f"joint_{j}" for j in range(29)])
    w("joint_vel.csv", jv, [f"joint_vel_{j}" for j in range(29)])
    w("body_pos.csv", P, [f"body_{b}_{c}" for b in range(14) for c in "xyz"])
    w("body_quat.csv", Q, [f"body_{b}_{c}" for b in range(14) for c in "wxyz"])
    w("body_lin_vel.csv", lin, [f"body_{b}_vel_{c}" for b in range(14) for c in "xyz"])
    w("body_ang_vel.csv", ang, [f"body_{b}_angvel_{c}" for b in range(14) for c in "xyz"])
    (out / "metadata.txt").write_text(
        f"Metadata for: {out.name}\n==============================\n\nBody part indexes:\n[{' '.join(f'{i:2d}' for i in BODY_IDX)}]\n\n"
        f"Total timesteps: {T}\n\nData arrays summary:\n  joint_pos: ({T}, 29) (float32)\n  joint_vel: ({T}, 29) (float32)\n"
        f"  body_pos_w: ({T}, 14, 3) (float32)\n  body_quat_w: ({T}, 14, 4) (float32)\n  body_lin_vel_w: ({T}, 14, 3) (float32)\n"
        f"  body_ang_vel_w: ({T}, 14, 3) (float32)\n  _body_indexes: (14,) (int64)\n  time_step_total: () (int64)\n")
    (out / "info.txt").write_text(note + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-squat", action="store_true")
    ap.add_argument("--traj", default=str(SCR / "traj/getup_v8.npz"))
    ap.add_argument("--out")
    ap.add_argument("--lead-in", type=float, default=1.0)
    ap.add_argument("--lead-out", type=float, default=3.0)
    ap.add_argument("--targets", action="store_true", help="joint_pos = the player's commanded targets (root pose still from the rollout)")
    a = ap.parse_args()
    if a.check_squat:
        check_squat()
        return
    rec, t_done, m = rollout(a.traj, a.lead_out)
    q = rec["tgt"] if a.targets else rec["q"]
    n_in = int(round(a.lead_in / 0.02))
    pos = np.concatenate([np.repeat(rec["pos"][:1], n_in, 0), rec["pos"]])
    quat = np.concatenate([np.repeat(rec["quat"][:1], n_in, 0), rec["quat"]])
    qm = np.concatenate([np.repeat(q[:1], n_in, 0), q])
    P, Q = fk_frames(m, pos, quat, qm)
    jp = qm[:, M2I]                                  # motor order -> IsaacLab order
    jv = np.zeros_like(jp)
    jv[:-1] = (jp[1:] - jp[:-1]) * 50
    jv[-1] = jv[-2]
    lin, ang = deploy_velocities(P, Q)
    note = (f"getup_v8 as a SONIC reference: nominal MuJoCo rollout ({'commanded targets' if a.targets else 'measured joints'}), "
            f"lead-in {a.lead_in} s lying, plan end at {t_done + a.lead_in:.2f} s, lead-out {a.lead_out} s balance hold; {len(jp)} frames at 50 Hz. "
            f"Final pelvis z {rec['z'][-1]:.3f} m tilt {rec['tilt'][-1]:.1f} deg. Bodies: {BODIES}")
    write_folder(a.out, jp, jv, P, Q, lin, ang, note)
    np.savez(Path(a.out) / "_rollout.npz", pos=pos, quat=quat, q_motor=qm, z=rec["z"], tilt=rec["tilt"], t_done=t_done, lead_in=a.lead_in)
    print(note)


if __name__ == "__main__":
    main()
