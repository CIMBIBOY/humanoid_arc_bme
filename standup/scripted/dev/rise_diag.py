import numpy as np, mujoco, sys
from gsim import Sim, place_on_feet, stance_calib
from balance import Balancer
from traj import sym_pose, gain_profile, target_at
from opt_stage import sample_cond
import sim_rise as SR
g=gain_profile(leg=2.0,arm=3.0,waist=4.0); keys=SR.rise_keys(0,g); T=int((keys[-1][0]+4)/0.02)
off=np.load('dev/ilc_off.npy'); rng=np.random.default_rng(1)
bal=dict(SR.BAL); 
if len(sys.argv)>1: bal.update(kx=float(sys.argv[1]),kv=float(sys.argv[2]),ky=float(sys.argv[3]),kvy=float(sys.argv[4]))
for k in range(12):
    c=sample_cond(rng); sim=Sim(c["rand"]); m,d=sim.m,sim.d
    place_on_feet(m,d,sim.qadr,sym_pose(SR.SQUAT)); d.qpos[2]+=0.005; mujoco.mj_forward(m,d); q0=sim.q()
    for _ in range(25): sim.step(q0+off[0],gain=g,dgain=np.sqrt(g))
    b=Balancer(**bal); emax=np.zeros(2); res='ok'
    for i in range(T):
        t=i*0.02; tgt,gg=target_at(keys,t,q0); cb,er=stance_calib(sim,tgt)
        o,e=b(sim.q(),d.qpos[3:7].copy(),cb,er); sim.step(tgt+off[i]+o,gain=gg,dgain=np.sqrt(gg))
        emax=np.maximum(emax,np.abs(e))
        if sim.pelvis_z()<0.18: res=f'fall t={t:.2f} e={np.round(e*100,1)}'; break
    print(k, c['rand']['friction'].__round__(2), round(c['rand']['dmass'],2), c['rand']['delay_steps'], res, 'emax cm', np.round(emax*100,1))
