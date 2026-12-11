import json, sys
import numpy as np
sys.path.insert(0, "pydeps")
from gsim import Sim, KP0, KD0, J
from player_core import Player, load_traj
tr = load_traj(sys.argv[1]); seed = int(sys.argv[2]); t0, t1 = float(sys.argv[3]), float(sys.argv[4])
sim = Sim({}); rng = np.random.default_rng(seed); sim.reset_lying(rng, joint_noise=0.15, yaw=0.0)
pl = Player(tr); pl.start(sim.q(), 0.0)
for i in range(int(t1 / 0.02)):
    t = i * 0.02
    c = pl.step(t, sim.q(), sim.dq(), sim.d.qpos[3:7].copy(), sim.gyro())
    sim.step(c["q"], gain=c["kp"] / KP0, dgain=c["kd"] / KD0)
    if t >= t0 and i % 10 == 0:
        e = pl.bal.error(sim.q(), sim.d.qpos[3:7].copy()) if tr["bal"][min(i, tr["T"]-1)] else [0, 0]
        q = sim.q(); qr = tr["q_ref"][min(i, tr["T"]-1)]
        print(f"t {t:.1f} {c['phase']:6s} z {sim.pelvis_z():.2f} tilt {sim.tilt_deg():4.0f} e {e[0]:+.3f} {e[1]:+.3f} "
              f"hip {q[0]:+.2f}/{qr[0]:+.2f} knee {q[3]:+.2f}/{qr[3]:+.2f} ank {q[4]:+.2f}/{c['q'][4]:+.2f} waist {q[14]:+.2f}/{qr[14]:+.2f} sh {q[15]:+.2f}")
