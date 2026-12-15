"""Supine -> prone roll exploration. python dev/roll.py out.png"""
import sys, json
import numpy as np
from gsim import Sim, Camera, render_sheet, J, DEFAULT
from traj import sym_pose, play
import stages as S
sim = Sim(); rng = np.random.default_rng(0); sim.reset_lying(rng, joint_noise=0.0, yaw=0.0, q_lying=sym_pose(S.LIE))
q0 = sim.q()
def pose(base, **kw):
    q = sym_pose(base).copy()
    for k, v in kw.items(): q[J[k]] = v
    return q
G = S.G_ARM
spec = json.loads(sys.argv[2])
keys = [(t, pose(b, **kw), G) for t, b, kw in spec]
cam = Camera(sim.m); shots = []
def on(s, t):
    if abs(t / 0.5 - round(t / 0.5)) < 1e-6:
        R = s.R(); shots.append((cam.shot(s), f"t={t:.1f} z={s.pelvis_z():.2f} fz={R[2,0]:+.2f}"))
play(sim, keys, 0, keys[-1][0] + 1.5, q_start=q0, on_step=on)
R = sim.R(); render_sheet(shots, sys.argv[1]); print("pelvis fwd z", round(R[2, 0], 2), "(-1 = prone)")
