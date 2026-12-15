import sys
import numpy as np
from gsim import Sim, KP0, KD0, Camera, render_sheet
from player_core import Player, load_traj
tr = load_traj(sys.argv[1]); seed = int(sys.argv[2]); t0, t1, dtf = float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
sim = Sim({"friction": float(sys.argv[7])} if len(sys.argv) > 7 else {}); rng = np.random.default_rng(seed); sim.reset_lying(rng, joint_noise=0.15, yaw=0.0)
pl = Player(tr); pl.start(sim.q(), 0.0); cam = Camera(sim.m); shots = []
for i in range(int(t1 / 0.02) + 1):
    t = i * 0.02; c = pl.step(t, sim.q(), sim.dq(), sim.d.qpos[3:7].copy(), sim.gyro())
    sim.step(c["q"], gain=c["kp"] / KP0, dgain=c["kd"] / KD0)
    if t >= t0 and abs(t / dtf - round(t / dtf)) < 1e-6:
        shots.append((cam.shot(sim), f"t={t:.1f} z={sim.pelvis_z():.2f} tilt={sim.tilt_deg():.0f} {c['phase']}"))
render_sheet(shots, sys.argv[3])
