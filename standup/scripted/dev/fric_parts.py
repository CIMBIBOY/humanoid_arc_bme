import sys
import numpy as np
from gsim import Sim, KP0, KD0
from player_core import Player, load_traj
tr = load_traj(sys.argv[1])
def run(f_base, parts, f_part, seed):
    sim = Sim({"friction": f_base}); m = sim.m
    for g in range(m.ngeom):
        nm = m.body(m.geom_bodyid[g]).name
        if any(p in nm for p in parts):
            m.geom_friction[g, 0] = f_part
    rng = np.random.default_rng(seed); sim.reset_lying(rng, joint_noise=0.15, yaw=0.0)
    pl = Player(tr); pl.start(sim.q(), 0.0); zs = []
    for i in range(int((tr["t_end"] + 3) / 0.02)):
        c = pl.step(i * 0.02, sim.q(), sim.dq(), sim.d.qpos[3:7].copy(), sim.gyro()); sim.step(c["q"], gain=c["kp"] / KP0, dgain=c["kd"] / KD0); zs.append(sim.pelvis_z())
    return min(zs[-150:]) > 0.73
for name, parts in [("hands", ["hand", "wrist"]), ("feet", ["ankle"]), ("pelvis", ["pelvis"]), ("hands+feet", ["hand", "wrist", "ankle"])]:
    print(name, "high (1.3), rest 0.6:", sum(run(0.6, parts, 1.3, s) for s in range(3)), "/3")
