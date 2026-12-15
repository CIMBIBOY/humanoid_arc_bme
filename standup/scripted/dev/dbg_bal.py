import numpy as np, math, mujoco
from sim_balance import calib
from gsim import Sim, place_on_feet, DEFAULT
from balance import Balancer
from traj import gain_profile
import sys
kx=float(sys.argv[1]); ky=float(sys.argv[2]); lg=float(sys.argv[3]); ag=float(sys.argv[4]) if len(sys.argv)>4 else lg
com_b,e0=calib()
sim=Sim(); m,d=sim.m,sim.d
place_on_feet(m,d,sim.qadr,DEFAULT); d.qpos[2]+=0.002; mujoco.mj_forward(m,d)
g=gain_profile(leg=lg); g[[4,5,10,11]]=ag
b=Balancer(kx=kx,kv=0.1*kx,ky=ky,kvy=0.1*ky,com_pelvis=com_b,e_ref=e0, max_shift=0.4)
for i in range(250):
    off,e=b(sim.q(),d.qpos[3:7].copy())
    sim.step(DEFAULT+off,gain=g,dgain=np.sqrt(g))
    if i%10==0:
        R=sim.R(); print(f"t {i*0.02:.2f} z {sim.pelvis_z():.3f} e {e[0]*100:+.1f},{e[1]*100:+.1f}cm off {off[4]:+.2f},{off[5]:+.2f} zaxis {R[0,2]:+.2f},{R[1,2]:+.2f} qerr knee {sim.q()[3]-DEFAULT[3]:+.2f} hip {sim.q()[0]-DEFAULT[0]:+.2f} ank {sim.q()[4]-DEFAULT[4]-off[4]:+.2f}")
