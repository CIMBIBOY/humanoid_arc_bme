import sys; _ARGS=list(sys.argv); sys.argv=['x','0','0']
import os; os.chdir('/media/satiadmin/data0/claude-tmp/claude-1000/s/271752353446/scratchpad/handsfree/a')
exec(open('/media/satiadmin/data0/claude-tmp/claude-1000/s/271752353446/scratchpad/kneelpkg/hybrid.py').read().split("if __name__=='__main__':")[0])
import mujoco
from player_core import Player as _P
def rollout_asym(path, cond, yaw, dy=0.0, kpL=1.0, extra=150, player_cls=None):
    cond=dict(cond); r=dict(cond['rand'] or {})
    if kpL!=1.0:
        ks=np.asarray(r.get('kp_scale',np.ones(29)),float).copy(); ks[0:6]*=kpL; r['kp_scale']=ks
    tr=load_traj(path); sim=Sim(r)
    if dy:
        sim.m.body_ipos[sim.torso,1]+=dy; mujoco.mj_setConst(sim.m,sim.d)
    rng=np.random.default_rng(cond['seed']); sim.reset_lying(rng,joint_noise=cond['noise'],yaw=yaw)
    mon=H.Monitor(sim,np.ones(29)); pl=(player_cls or Player)(tr); pl.start(sim.q(),0.0)
    zmax=0; rollmax=0
    for i in range(tr['T']+extra):
        t=i*0.02; cmd=pl.step(t,sim.q(),sim.dq(),sim.d.qpos[3:7].copy(),sim.gyro())
        H.step_mon(sim,cmd['q'],cmd['kp']/KP0,cmd['kd']/KD0,mon)
        Rm=sim.d.xmat[sim.pelvis].reshape(3,3); ro=np.degrees(np.arcsin(np.clip(Rm[2,1],-1,1)))
        if 9.0<t<16: zmax=max(zmax,sim.pelvis_z()); rollmax=max(rollmax,abs(ro)) if sim.pelvis_z()>0.12 else rollmax
    s=mon.summary(); stood=sim.pelvis_z()>0.70 and sim.tilt_deg()<5
    return dict(stood=bool(stood),zmax=round(zmax,2),rollmax=round(rollmax,0),t_floor=s['t_floor'],t_self=s['t_self'])
def summarize(tag,rs):
    side=sum(1 for r in rs if not r['stood'] and r['rollmax']>25)
    print(f"{tag:34s} stood {sum(r['stood'] for r in rs):2d}/{len(rs)}  side-falls {side}  lift>0.2 {sum(1 for r in rs if r['zmax']>0.2)}  floor {np.mean([r['t_floor'] for r in rs]):.2f}")
if __name__=='__main__':
    p=_ARGS[1]; cs=H.conditions(7,20,cal=True)
    from multiprocessing import Pool
    cfg=[(0.0,1.0),(0.015,1.0),(0.03,1.0),(0.0,0.85),(0.015,0.9)]
    with Pool(20) as pp: R=pp.starmap(rollout_asym,[(p,*c,dy,kl) for dy,kl in cfg for c in cs])
    for i,(dy,kl) in enumerate(cfg): summarize(f"{p.split('/')[-1]} dy{dy} kpL{kl}",R[i*20:(i+1)*20])
