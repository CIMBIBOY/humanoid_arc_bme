import sys
import numpy as np
from gsim import Sim, KP0, KD0, JOINTS
from player_core import Player, load_traj
from evaluate import VEL_LIM
tr = load_traj(sys.argv[1]); sim = Sim({}); rng = np.random.default_rng(int(sys.argv[2])); sim.reset_lying(rng, joint_noise=0.15, yaw=0.0)
pl = Player(tr); pl.start(sim.q(), 0.0); ev = []
for i in range(int(tr["t_end"] / 0.02)):
    t = i * 0.02; c = pl.step(t, sim.q(), sim.dq(), sim.d.qpos[3:7].copy(), sim.gyro())
    sim.step(c["q"], gain=c["kp"] / KP0, dgain=c["kd"] / KD0)
    r = np.abs(sim.dq()) / VEL_LIM
    if r.max() > 0.6: ev.append((round(t, 2), JOINTS[int(r.argmax())], round(float(r.max()), 2), round(float(np.abs(sim.dq()).max()), 1), c["phase"]))
for e in ev[:40]: print(e)
