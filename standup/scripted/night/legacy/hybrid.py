import sys, json; _a=list(sys.argv); sys.argv=["rt"]; exec(open('rt.py').read().split('if __name__')[0])
import numpy as np
from player_core import load_traj, validate
from gsim import Sim
K=sys.argv_k if hasattr(sys,'argv_k') else (__import__('os').environ['ARC_SCRATCH_DIR'] + '/kneelpkg')
A=dict(np.load('../board/situp_roundtrip.npz')); V=dict(np.load(str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/traj/getup_v9.npz')))
def build(hold_rows=50, blend_rows=75):
    na=75+hold_rows; j=int(np.argmax(V['phase']==1))
    qa=A['q_ref'][:na]; qb=V['q_ref'][j]
    s=np.linspace(0,1,blend_rows+1)[1:]; s=3*s*s-2*s*s*s
    qbl=qa[-1][None]*(1-s[:,None])+qb[None]*s[:,None]
    kpa=A['kp'][:na]; kdA=A['kd'][:na]
    kpb=np.maximum(A['kp'][na-1],V['kp'][j])[None].repeat(blend_rows,0); kdb=np.maximum(A['kd'][na-1],V['kd'][j])[None].repeat(blend_rows,0)
    out={}
    out['q_ref']=np.vstack([qa,qbl,V['q_ref'][j:]]); out['kp']=np.vstack([kpa,kpb,V['kp'][j:]]); out['kd']=np.vstack([kdA,kdb,V['kd'][j:]])
    n0=na+blend_rows
    out['bal']=np.concatenate([np.zeros(n0),V['bal'][j:]])
    out['com_b']=np.vstack([np.repeat(V['com_b'][j][None],n0,0),V['com_b'][j:]]); out['e_ref']=np.vstack([np.repeat(V['e_ref'][j][None],n0,0),V['e_ref'][j:]])
    out['tilt_lim']=np.concatenate([np.full(n0,180.0),V['tilt_lim'][j:]])
    out['phase']=np.concatenate([np.zeros(na,int),np.ones(blend_rows,int),V['phase'][j:]]).astype(np.int64)
    out['phase_names']=V['phase_names']
    for k in ('dt','kx','kv','ky','kvy','max_shift','hip_k','retry_max','retry_kp_scale','retry_phase','retry_fwd_z'): out[k]=V[k]
    out['retry_row']=np.array(int(V['retry_row'])-j+n0)
    return out
def rollout(path,cond,yaw,extra=150):
    tr=load_traj(path); sim=Sim(cond['rand']); rng=np.random.default_rng(cond['seed']); sim.reset_lying(rng,joint_noise=cond['noise'],yaw=yaw)
    mon=H.Monitor(sim,np.ones(29)); pl=Player(tr); pl.start(sim.q(),0.0)
    for i in range(tr['T']+extra):
        t=i*0.02; cmd=pl.step(t,sim.q(),sim.dq(),sim.d.qpos[3:7].copy(),sim.gyro())
        H.step_mon(sim,cmd['q'],cmd['kp']/KP0,cmd['kd']/KD0,mon)
    s=mon.summary(); stood=sim.pelvis_z()>0.70 and sim.tilt_deg()<5
    return dict(stood=bool(stood),z=round(sim.pelvis_z(),3),tilt=round(sim.tilt_deg(),1),t_floor=s['t_floor'],t_self=s['t_self'],min_clear=s['min_clear'],heat_lsp=round(float(mon.heat[15]),2),heat_rsp=round(float(mon.heat[22]),2),retries=pl.retries)
if __name__=='__main__':
    hold,blend=int(_a[1]),int(_a[2])
    out=build(hold,blend); p=f'{K}/hybrid_h{hold}_b{blend}.npz'; np.savez(p,**out)
    print(p,'rows',len(out['q_ref']),'validate',validate(load_traj(p),need_envelope=True))
    cs=H.conditions(7,10,cal=True)
    from multiprocessing import Pool
    with Pool(6) as pp: R=pp.starmap(rollout,[(p,*c) for c in cs]+[(str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/traj/getup_v9.npz'),*c) for c in cs[:4]])
    for tag,rs in (('HYBRID',R[:10]),('v9',R[10:])):
        print(tag,'stood',sum(r['stood'] for r in rs),'/',len(rs),'t_floor mean',round(np.mean([r['t_floor'] for r in rs]),2),'max',max(r['t_floor'] for r in rs),'t_self max',max(r['t_self'] for r in rs),'heat LSP max',max(r['heat_lsp'] for r in rs))
        for r in rs: print('  ',r)
