"""Prone route exploration: start face down, push up to hands+feet (bear), walk COM back over the feet into a squat.
python dev/prone.py out.png [keys module var]"""
import sys, math, json
import numpy as np, mujoco
from gsim import Sim, Camera, render_sheet
from traj import sym_pose, gain_profile, play
import stages as S
def reset_prone(sim, q29, rng=None, yaw=0.0):
    m, d = sim.m, sim.d
    mujoco.mj_resetData(m, d)
    q = np.zeros(4); qy = np.zeros(4); qp = np.zeros(4)
    mujoco.mju_axisAngle2Quat(qy, [0, 0, 1], yaw); mujoco.mju_axisAngle2Quat(qp, [0, 1, 0], math.pi / 2)
    mujoco.mju_mulQuat(q, qy, qp)
    d.qpos[0:3] = [0, 0, 0.12]; d.qpos[3:7] = q; d.qpos[sim.qadr] = q29
    mujoco.mj_forward(m, d)
    for _ in range(100):
        sim.step(q29)
G = S.G_ARM
GL = S.G_LEG
PRONE = [0, 0, 0, 0, 0, 0, 0.25, 1.5, 0]
KEYS = json.loads(sys.argv[2]) if len(sys.argv) > 2 else None
if __name__ == "__main__":
    sim = Sim(); q0 = sym_pose(PRONE); reset_prone(sim, q0)
    keys = [(t, sym_pose(v), GL) for t, v in KEYS]
    cam = Camera(sim.m); shots = []
    def on(s, t):
        if abs(t / 0.5 - round(t / 0.5)) < 1e-6:
            shots.append((cam.shot(s), f"t={t:.1f} z={s.pelvis_z():.2f} tilt={s.tilt_deg():.0f}"))
    play(sim, keys, 0, keys[-1][0] + 2, q_start=q0, on_step=on)
    render_sheet(shots, sys.argv[1]); print("end z", round(sim.pelvis_z(), 3), "tilt", round(sim.tilt_deg(), 1))
