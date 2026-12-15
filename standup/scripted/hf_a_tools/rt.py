import sys, os, json; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[3] / 'standup/scripted')); sys.path.insert(0,'.')
import numpy as np
import hf_build as B, hf_lib as H, hf_plan as HP
from hf_floor import gains
from hf_build import P
from make_traj import traj_dict
from player_core import Player
from gsim import KP0, KD0, EFF
a=np.array(json.load(open(os.environ.get('SITJ','sitr0.json')))['x'][:13])
def keys_rt(a,hold=3.0,low=(2.2,1.6,1.2),rest=2.5):
    ks=B.sit_keys(a); t=ks[-1][0]; q_end=ks[-1][1]; G=ks[-1][2]
    keys=[(tt,q,g,"situp",False) for (tt,q,g) in ks]
    keys.append((t+hold,q_end,G,"hold",False))
    t+=hold
    Gl=gains(arm=1.5,leg=2.0)
    hip_end=a[7]
    # lowering: hip flexion -> 0 in 3 steps, arms hang (sh -0.1, roll 0.3, elbow 0.3)
    pts=[(-0.9*abs(hip_end)/abs(hip_end)*0.55,),]
    path=[hip_end*0.45,hip_end*0.12,0.0]
    for h,d in zip(path,low):
        t+=d
        keys.append((t,P(h,0.0,0.0,0.0,-0.1,0.3,0.3),Gl,"lower",False))
    t+=rest
    keys.append((t,HP.Q_LIE0.copy(),Gl,"rest",False))
    keys.append((t+5.0,HP.Q_LIE0.copy(),Gl,"rest",False))
    return keys
def plan_rt(a,**kw):
    ks=keys_rt(a,**kw)
    tr=traj_dict(ks,HP.BAL,HP.Q_LIE0)
    T=tr['T']
    tr['bal']=np.zeros(T); tr['tilt_lim']=np.full(T,180.0)
    tr['phase']=np.array(tr['phase']); 
    tr['bal'][-1]=1e-9; tr['tilt_lim'][-1]=178.0
    tr.update(retry_row=-1,retry_max=0,hip_k=0.0,kx=0.0,kv=0.0,ky=0.0,kvy=0.0,max_shift=0.0)
    return tr
def run(tr,cond,yaw):
    from gsim import Sim
    sim=Sim(cond['rand']); rng=np.random.default_rng(cond['seed']); sim.reset_lying(rng,joint_noise=cond['noise'],yaw=yaw)
    mon=H.Monitor(sim,np.ones(29)); pl=Player(tr); pl.start(sim.q(),0.0)
    tilt=[];z=[];vr=[]
    for i in range(tr['T']):
        t=i*0.02; cmd=pl.step(t,sim.q(),sim.dq(),sim.d.qpos[3:7].copy(),sim.gyro())
        H.step_mon(sim,cmd['q'],cmd['kp']/KP0,cmd['kd']/KD0,mon)
        tilt.append(sim.tilt_deg()); z.append(sim.pelvis_z()); vr.append(float(np.max(np.abs(sim.dq())/H.VEL_LIM)))
    tilt=np.array(tilt); s=mon.summary()
    ph=np.array(tr['phase'])
    hold_idx=np.nonzero(ph==tr['phase_names'].index('hold'))[0]
    sit_ok=bool(tilt[hold_idx][-50:].max()<20) if len(hold_idx) else False
    lie_ok=bool(tilt[-50:].min()>70)
    # sag: heat sh 
    return dict(sit_ok=sit_ok,lie_ok=lie_ok,tilt_hold_max=float(tilt[hold_idx][-50:].max()),tilt_end=float(tilt[-1]),vr=max(vr),mon=mon,**s)
if __name__=="__main__":
    tr=plan_rt(a)
    print('rows',tr['T'],'dur',tr['t_end'])
    cs=H.conditions(int(sys.argv[1]) if len(sys.argv)>1 else 7,20,cal=True)
    from multiprocessing import Pool
    def f(ci): 
        r=run(tr,*ci); m=r.pop('mon'); r['heat']=[round(float(v),2) for v in m.heat[15:29]]; r['t90']=[round(float(v),2) for v in m.t90[15:29]]; return r
    with Pool(6) as p: R=p.map(f,cs)
    n=len(R)
    print('sit_ok',sum(r['sit_ok'] for r in R),'lie_ok',sum(r['lie_ok'] for r in R),'both',sum(r['sit_ok'] and r['lie_ok'] for r in R),'/',n)
    print('min_clear min',min(r['min_clear'] for r in R),'t_floor max',max(r['t_floor'] for r in R),'t_self max',max(r['t_self'] for r in R),'t_clear max',max(r['t_clear'] for r in R))
    print('arm t90 max (any motor)',max(max(r['t90']) for r in R),'t90c',max(r['arm_t90c_max'] for r in R),'sh peak frac',max(r['sh_peak'] for r in R),'vr',max(r['vr'] for r in R),'wrist lim',max(r['wrist_lim_max'] for r in R))
    H_=np.array([r['heat'] for r in R]); print('heat max per motor',np.round(H_.max(0),2),' (idx 0=Lsh_pitch, 7=Rsh_pitch)')
    for r in R[:20]: print(r['sit_ok'],r['lie_ok'],round(r['tilt_hold_max'],0),round(r['tilt_end'],0),r['t_floor'],r['t_self'],r['min_clear'])
    json.dump(a.tolist(),open('rt_a.json','w'))
    keep=['q_ref','kp','kd','bal','com_b','e_ref','phase','phase_names','tilt_lim','dt','kx','kv','ky','kvy','max_shift','hip_k','retry_row','retry_max']
    np.savez(sys.argv[2],**{k:(np.array(tr[k]) if k=='phase_names' else tr[k]) for k in keep})
    import hashlib; print('saved',sys.argv[2],hashlib.sha256(open(sys.argv[2],'rb').read()).hexdigest())
    import player_core as PC; print('validate',PC.validate(PC.load_traj(sys.argv[2]),need_envelope=True))
    cp=np.abs(np.diff(tr['q_ref'],axis=0)).max(0)*50; print('cmd peak rad/s per arm joint',np.round(cp[15:29],1),'max over all',round(float(cp.max()),1))
