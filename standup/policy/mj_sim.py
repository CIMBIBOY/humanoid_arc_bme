"""MuJoCo sim-to-sim check of the get-up policy (CPU, no Kit) and still-frame rendering.

Model: GR00T motionbricks g1_29dof_with_hand.xml (real meshes), every mesh geom made collidable (MuJoCo convex hulls),
so the contact geometry differs from Isaac's collision shapes on purpose. PD + torque-speed limits computed here at
the physics rate, exactly the formulas of the Isaac env (robot_params.py).

    MUJOCO_GL=egl python.sh mj_sim.py --policy onnx/standup.onnx --episodes 20 --seed 0 [--prone 0.0] [--frames DIR]
    MUJOCO_GL=egl python.sh mj_sim.py --replay logs/x.npy --frames DIR     # render a recorded Isaac trajectory
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from standup import robot_params as P  # noqa: E402

import mujoco  # noqa: E402

if not os.environ.get("GR00T_WBC_DIR"):
    raise ImportError("set GR00T_WBC_DIR to the GR00T-WholeBodyControl checkout (it holds the G1 MuJoCo model)")
XML = os.path.join(os.environ["GR00T_WBC_DIR"], "motionbricks/assets/skeletons/g1/g1_29dof_with_hand.xml")


def build_model(dt=0.002, floor_friction=1.0):
    spec = mujoco.MjSpec.from_file(XML)
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            # robot geoms touch the floor only (robot-robot mesh-hull contacts chattered: lying robot spun at 5 rad/s)
            g.contype, g.conaffinity, g.condim = 2, 1, 3
            g.friction = [floor_friction, 0.005, 0.0001]  # MuJoCo takes the max of the pair: keep equal so low floor friction is real
    w = spec.worldbody
    fl = w.add_geom()
    fl.type = mujoco.mjtGeom.mjGEOM_PLANE
    fl.size = [0, 0, 0.05]
    fl.contype, fl.conaffinity, fl.condim = 1, 2, 3
    fl.friction = [floor_friction, 0.005, 0.0001]
    fl.rgba = [0.55, 0.6, 0.65, 1]
    li = w.add_light()
    li.pos = [0, 0, 4]
    li.dir = [0, 0, -1]
    li.diffuse = [0.8, 0.8, 0.8]
    spec.option.timestep = dt
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    m = spec.compile()
    m.vis.global_.offwidth, m.vis.global_.offheight = 640, 480
    return m


class Sim:
    def __init__(self, floor_friction=1.0, dt=0.002):
        self.m = build_model(dt, floor_friction)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in P.JOINTS])
        self.dadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in P.JOINTS])
        self.hand = [i for i in range(m.njnt) if "hand" in m.joint(i).name]
        self.hand_q = np.array([m.jnt_qposadr[i] for i in self.hand])
        self.hand_d = np.array([m.jnt_dofadr[i] for i in self.hand])
        self.kp = np.array(P.KP)
        self.kd = np.array(P.KD)
        self.eff = np.array(P.EFFORT, float)
        self.vel = np.array(P.VELOCITY)
        self.sat = np.array([{88: 180, 139: 180, 50: 70, 25: 35, 5: 7}[e] for e in P.EFFORT], float)
        for j, i in enumerate(P.JOINTS):  # hip yaw / waist yaw are 7520-14: saturation 120
            if "hip_yaw" in i or i == "waist_yaw_joint":
                self.sat[j] = 120
        m.dof_armature[self.dadr] = np.array(P.ARMATURE)
        self.lo = m.jnt_range[[m.joint(j).id for j in P.JOINTS], 0] + 0.02
        self.hi = m.jnt_range[[m.joint(j).id for j in P.JOINTS], 1] - 0.02
        for n, (lo, hi) in ({} if os.environ.get("STANDUP_NO_TARGET_LIMITS") else P.TARGET_LIMITS).items():
            k = P.JOINTS.index(n)
            self.lo[k], self.hi[k] = max(self.lo[k], lo), min(self.hi[k], hi)
        self.default = np.array(P.DEFAULT_ANGLES)
        self.n_sub = int(round(P.CONTROL_DT / m.opt.timestep))
        self.torso = m.body("torso_link").id
        self.pelvis = m.body("pelvis").id
        self.tau = np.zeros(29)
        self.assist = 0.0  # same as the Isaac curriculum force: c*m*g*clip((0.75-z)/0.25,0,1) upward on the torso
        self.mass = float(m.body_subtreemass[1])

    def reset_lying(self, rng, prone=False, joint_noise=0.15):
        d, m = self.d, self.m
        mujoco.mj_resetData(m, d)
        pitch = (math.pi / 2 if prone else -math.pi / 2) + rng.uniform(-0.1, 0.1)
        roll = rng.uniform(-0.15, 0.15)
        yaw = rng.uniform(-math.pi, math.pi)
        q = np.zeros(4)
        qy, qp, qr = np.zeros(4), np.zeros(4), np.zeros(4)
        mujoco.mju_axisAngle2Quat(qy, [0, 0, 1], yaw)
        mujoco.mju_axisAngle2Quat(qp, [0, 1, 0], pitch)
        mujoco.mju_axisAngle2Quat(qr, [0, 0, 1], roll)
        t = np.zeros(4)
        mujoco.mju_mulQuat(t, qp, qr)
        mujoco.mju_mulQuat(q, qy, t)
        d.qpos[0:3] = [0, 0, 0.10]
        d.qpos[3:7] = q  # w x y z
        qj = np.array(P.LYING_ANGLES) + rng.uniform(-joint_noise, joint_noise, 29)
        d.qpos[self.qadr] = np.clip(qj, self.lo, self.hi)
        mujoco.mj_forward(m, d)
        self.prev_tgt = d.qpos[self.qadr].copy()
        self.last_a = np.zeros(29)
        self.hist = None
        # settle 0.3 s holding the lying pose (the robot lies still before the policy starts)
        for _ in range(int(0.3 / m.opt.timestep)):
            self._pd(self.prev_tgt)
            mujoco.mj_step(m, d)

    def set_pose(self, root_pos, root_quat_wxyz, qj):
        self.d.qpos[0:3] = root_pos
        self.d.qpos[3:7] = root_quat_wxyz
        self.d.qpos[self.qadr] = qj
        mujoco.mj_forward(self.m, self.d)

    def _pd(self, tgt):
        d = self.d
        q, qd = d.qpos[self.qadr], d.qvel[self.dadr]
        tau = self.kp * (tgt - q) - self.kd * qd
        # DC-motor torque-speed box (Isaac Lab DCMotor), then +-effort
        v = np.clip(qd, -self.vel * (1 + self.eff / self.sat), self.vel * (1 + self.eff / self.sat))
        hi = np.minimum(self.sat * (1.0 - v / self.vel), self.eff)
        lo = np.maximum(self.sat * (-1.0 - v / self.vel), -self.eff)
        tau = np.clip(tau, lo, hi)
        d.qfrc_applied[:] = 0
        d.qfrc_applied[self.dadr] = tau
        d.qfrc_applied[self.hand_d] = np.clip(2.0 * (0 - d.qpos[self.hand_q]) - 0.1 * d.qvel[self.hand_d], -1, 1)
        self.tau = tau

    # --- observation, same layout as the Isaac env (term-major history, oldest first)
    def frame(self):
        d = self.d
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, d.qpos[3:7])
        R = R.reshape(3, 3)
        ang_vel_b = d.qvel[3:6].copy()  # MuJoCo free-joint angular velocity is in the body frame
        grav_b = R.T @ np.array([0, 0, -1.0])
        jp = d.qpos[self.qadr] - self.default
        jv = d.qvel[self.dadr]
        return [ang_vel_b * 0.25, grav_b, jp, jv * 0.05, self.last_a.copy()]

    def obs(self):
        f = self.frame()
        if self.hist is None:
            self.hist = [[x.copy() for _ in range(P.HISTORY)] for x in f]
        else:
            for k, x in enumerate(f):
                self.hist[k] = self.hist[k][1:] + [x]
        return np.concatenate([np.concatenate(h) for h in self.hist]).astype(np.float32)

    def step(self, a):
        a = np.clip(a, -P.ACTION_CLIP, P.ACTION_CLIP)
        desired = self.default + P.ACTION_SCALE * a
        tgt = self.prev_tgt + P.ACTION_EMA * (desired - self.prev_tgt)
        tgt = np.clip(tgt, self.lo, self.hi)
        self.prev_tgt = tgt
        self.last_a = a
        self.d.xfrc_applied[:] = 0
        if self.assist > 0:
            gate = min(max((0.75 - self.pelvis_z()) / 0.25, 0.0), 1.0)
            self.d.xfrc_applied[self.torso, 2] = self.assist * self.mass * 9.81 * gate
        for _ in range(self.n_sub):
            self._pd(tgt)
            mujoco.mj_step(self.m, self.d)

    def pelvis_z(self):
        return float(self.d.qpos[2])

    def torso_up(self):
        return float(self.d.xmat[self.torso].reshape(3, 3)[2, 2])


def load_policy(path):
    if path.endswith(".onnx"):
        import onnx
        from onnx.reference import ReferenceEvaluator
        sess = ReferenceEvaluator(onnx.load(path))
        name = sess.input_names[0]
        return lambda o: sess.run(None, {name: o[None]})[0][0]
    import torch
    torch.set_num_threads(1)
    pol = torch.jit.load(path)
    return lambda o: pol(torch.from_numpy(o)[None]).detach().numpy()[0]


def render(sim, path, cam_dist=2.6, az=None):
    r = mujoco.Renderer(sim.m, 480, 640)
    if az is None:  # look from the robot's side: perpendicular to its long axis (lying) or its facing (standing)
        R = sim.d.xmat[sim.pelvis].reshape(3, 3)
        ax = R[:, 2] if np.hypot(R[0, 2], R[1, 2]) > 0.3 else R[:, 0]
        az = math.degrees(math.atan2(ax[1], ax[0])) + 90.0
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [sim.d.qpos[0], sim.d.qpos[1], 0.45]
    cam.distance, cam.azimuth, cam.elevation = cam_dist, az, -15
    r.update_scene(sim.d, camera=cam)
    img = r.render()
    from PIL import Image
    Image.fromarray(img).save(path)
    r.close()


def judge(log):
    """Success = during the last 3 s: pelvis z in [0.70, 0.86] all the time, torso up > cos(15 deg),
    mean |joint vel| < 0.3 rad/s, final leg joints within 0.15 rad of the default pose."""
    z, up, jv, legerr = (np.array(log[k]) for k in ("z", "up", "jv", "legerr"))
    n = int(3.0 / P.CONTROL_DT)
    last = slice(len(z) - n, len(z))
    ok = bool((z[last] > 0.70).all() and (z[last] < 0.86).all() and (up[last] > math.cos(math.radians(15))).all()
              and jv[last].mean() < 0.3 and legerr[-1] < 0.15)
    k10 = int(10.0 / P.CONTROL_DT)
    stay = bool(len(z) > k10 + 10 and (z[k10:] > 0.65).all() and (up[k10:] > math.cos(math.radians(25))).all())
    t_up = next((i * P.CONTROL_DT for i in range(len(z)) if z[i] > 0.70 and up[i] > 0.95), None)
    return ok, t_up, stay


def run_episodes(policy_path, episodes, seed, prone_frac, seconds, frames_dir=None, friction_range=(0.5, 1.1), assist=0.0):
    pol = load_policy(policy_path)
    rng = np.random.default_rng(seed)
    out = []
    for ep in range(episodes):
        fr = rng.uniform(*friction_range)
        sim = Sim(floor_friction=fr)
        prone = rng.random() < prone_frac
        sim.reset_lying(rng, prone=prone)
        sim.assist = assist
        log = {"z": [], "up": [], "jv": [], "legerr": [], "taumax_frac": []}
        steps = int(seconds / P.CONTROL_DT)
        snap = {0, int(1.0 / P.CONTROL_DT), int(2.0 / P.CONTROL_DT), int(3.0 / P.CONTROL_DT), int(5.0 / P.CONTROL_DT), steps - 1}
        for i in range(steps):
            a = pol(sim.obs())
            sim.step(a)
            log["z"].append(sim.pelvis_z())
            log["up"].append(sim.torso_up())
            log["jv"].append(float(np.abs(sim.d.qvel[sim.dadr]).mean()))
            log["legerr"].append(float(np.abs(sim.d.qpos[sim.qadr][:12] - sim.default[:12]).max()))
            log["taumax_frac"].append(float(np.max(np.abs(sim.tau) / sim.eff)))
            if frames_dir and ep < 3 and i in snap:
                os.makedirs(frames_dir, exist_ok=True)
                render(sim, f"{frames_dir}/ep{ep}_{'prone' if prone else 'supine'}_t{i*P.CONTROL_DT:04.1f}.png")
        ok, t_up, stay = judge(log)
        res = {"ep": ep, "prone": bool(prone), "friction": round(float(fr), 3), "success": ok, "stay_after_10s": stay, "t_up": t_up,
               "final_z": round(log["z"][-1], 3), "final_up": round(log["up"][-1], 3),
               "max_z": round(max(log["z"]), 3), "final_legerr": round(log["legerr"][-1], 3)}
        print(json.dumps(res), flush=True)
        out.append(res)
    n_ok = sum(r["success"] for r in out)
    print(json.dumps({"summary": True, "episodes": episodes, "success": n_ok, "stay_after_10s": sum(r["stay_after_10s"] for r in out),
                      "supine": [sum(r["success"] for r in out if not r["prone"]), sum(1 for r in out if not r["prone"])],
                      "prone": [sum(r["success"] for r in out if r["prone"]), sum(1 for r in out if r["prone"])]}))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prone", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--frames")
    ap.add_argument("--replay")
    ap.add_argument("--assist", type=float, default=0.0)
    ap.add_argument("--hold-lying", action="store_true", help="no policy: hold the lying pose (model check)")
    a = ap.parse_args()
    if a.replay:
        tr = np.load(a.replay)
        envs = range(tr.shape[1]) if tr.ndim == 3 else [None]
        sim = Sim()
        os.makedirs(a.frames, exist_ok=True)
        times = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, (len(tr) - 1) * P.CONTROL_DT]
        idx = sorted(set(min(len(tr) - 1, int(round(t / P.CONTROL_DT))) for t in times))
        from PIL import Image
        for e in envs:
            tiles = []
            for i in idx:
                x = tr[i] if e is None else tr[i, e]
                sim.set_pose(x[0:3], [x[6], x[3], x[4], x[5]], x[7:36])  # isaac quat x y z w -> mujoco w x y z
                p = f"{a.frames}/replay_e{e}_{i:04d}.png"
                render(sim, p)
                tiles.append(Image.open(p).resize((320, 240)))
            sheet = Image.new("RGB", (320 * len(tiles), 240))
            for k, t in enumerate(tiles):
                sheet.paste(t, (320 * k, 0))
            sheet.save(f"{a.frames}/sheet_e{e}.png")
        print("rendered steps", idx, "times", [round(i * P.CONTROL_DT, 2) for i in idx])
    elif a.hold_lying:
        rng = np.random.default_rng(a.seed)
        sim = Sim()
        sim.reset_lying(rng)
        print("lying pelvis z", sim.pelvis_z(), "torso up", sim.torso_up())
        os.makedirs(a.frames, exist_ok=True)
        render(sim, f"{a.frames}/mj_lying.png")
    else:
        run_episodes(a.policy, a.episodes, a.seed, a.prone, a.seconds, a.frames, assist=a.assist)
