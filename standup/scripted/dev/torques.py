import numpy as np, sys
from gsim import Sim, KP0, KD0, EFF
from player_core import Player, load_traj
tr=load_traj(sys.argv[1]); t_from=float(sys.argv[2]); t_to=float(sys.argv[3]); idx=[int(x) for x in sys.argv[4].split(',')]
sim=Sim(); rng=np.random.default_rng(0); sim.reset_lying(rng, joint_noise=0, yaw=0.0)
pl=Player(tr); pl.start(sim.q(),0)
for i in range(int(t_to/0.02)):
    t=i*0.02; cmd=pl.step(t,sim.q(),sim.dq(),sim.d.qpos[3:7].copy(),sim.gyro()); sim.step(cmd["q"],gain=cmd["kp"]/KP0,dgain=cmd["kd"]/KD0)
    if t>=t_from and i%10==0:
        q=sim.q(); print(f"t {t:.1f} z {sim.pelvis_z():.2f} "+" ".join(f"j{j}: q {q[j]:+.2f} tgt {cmd['q'][j]:+.2f} tau {sim.tau[j]:+.1f}/{EFF[j]:.0f}" for j in idx))
