import numpy as np, mujoco, json, sys
from gsim import Sim, place_on_feet, DEFAULT, stance_calib
from balance import Balancer
from traj import sym_pose, gain_profile, target_at
from opt_stage import sample_cond
import sim_rise as SR
g=gain_profile(leg=2.0,arm=3.0,waist=4.0)
keys=SR.rise_keys(0,g); T=int((keys[-1][0]+4)/0.02)
def run(off, cond=None, rec=False):
    sim=Sim(cond["rand"] if cond else None); m,d=sim.m,sim.d
    place_on_feet(m,d,sim.qadr,sym_pose(SR.SQUAT)); d.qpos[2]+=0.005; mujoco.mj_forward(m,d)
    q0=sim.q()
    for _ in range(25): sim.step(q0+off[0],gain=g,dgain=np.sqrt(g))
    b=Balancer(**SR.BAL); err=np.zeros((T,29)); zs=[]
    for i in range(T):
        t=i*0.02; tgt,gg=target_at(keys,t,q0); cb,er=stance_calib(sim,tgt)
        o,e=b(sim.q(),d.qpos[3:7].copy(),cb,er)
        sim.step(tgt+off[i]+o,gain=gg,dgain=np.sqrt(gg)); err[i]=tgt-sim.q(); zs.append(sim.pelvis_z())
        if sim.pelvis_z()<0.18: return False, err, i
    L=np.array(zs[-150:]); return bool(L.min()>0.73 and sim.tilt_deg()<10), err, T
best=(9,None); off=np.zeros((T,29)); mask=np.zeros(29); mask[[0,1,2,3,6,7,8,9,12,13,14]]=1
for it in range(8):
    ok,err,n=run(off)
    print('iter',it,'ok',ok,'steps',n,'rms err legs/waist',np.round(np.sqrt((err[:n]**2).mean(0))[[0,3,14]],3))
    sc=np.sqrt((err[:n]**2).mean()) if ok else 9
    if sc<best[0]: best=(sc,off.copy())
    sm=np.copy(err); 
    for k in range(1,len(sm)): sm[k]=0.8*sm[k-1]+0.2*err[k]
    off[:n]+=0.5*sm[:n]*mask
off=best[1]; np.save('dev/ilc_off.npy',off)
rng=np.random.default_rng(1); r=[run(off,sample_cond(rng))[0] for _ in range(20)]; print('random 20:',sum(r))
