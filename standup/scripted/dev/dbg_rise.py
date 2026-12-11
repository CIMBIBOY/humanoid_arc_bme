import numpy as np, mujoco, sys
from gsim import Sim, place_on_feet, DEFAULT, stance_calib
from balance import Balancer
from traj import sym_pose, gain_profile, target_at
import sim_rise as SR
kx=float(sys.argv[1]) if len(sys.argv)>1 else 20
sim=Sim(); m,d=sim.m,sim.d
place_on_feet(m,d,sim.qadr,sym_pose(SR.SQUAT)); d.qpos[2]+=0.005; mujoco.mj_forward(m,d)
g=gain_profile(leg=2.0,arm=3.0,waist=4.0); q0=sim.q()
for _ in range(25): sim.step(q0,gain=g,dgain=np.sqrt(g))
keys=SR.rise_keys(0,g); b=Balancer(kx=kx,kv=0.15*kx,ky=8,kvy=1.2)
for i in range(300):
    t=i*0.02; tgt,gg=target_at(keys,t,q0); cb,er=stance_calib(sim,tgt)
    off,e=b(sim.q(),d.qpos[3:7].copy(),cb,er); sim.step(tgt+off,gain=gg,dgain=np.sqrt(gg))
    if i%10==0:
        q=sim.q(); fb=sim.contact_forces()
        print(f"t {t:.1f} z {sim.pelvis_z():.3f} e {e[0]*100:+.1f},{e[1]*100:+.1f} off {off[4]:+.2f} err hip {q[0]-tgt[0]:+.2f} knee {q[3]-tgt[3]:+.2f} ank {q[4]-tgt[4]-off[4]:+.2f} waist {q[14]-tgt[14]:+.2f} tilt {sim.tilt_deg():.0f} fbody {fb[1]:.0f}")
