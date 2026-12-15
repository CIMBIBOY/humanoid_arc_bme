import sys, os, json, time; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[3] / 'standup/scripted')); sys.path.insert(0,'.')
import numpy as np, cma
from multiprocessing import Pool
import hf_build as B, hf_lib as H, hf_plan as HP
from make_traj import traj_dict
from player_core import Player
from gsim import Sim, KP0, KD0
from opt_stage import sample_cond
LO=B.LO_S.copy(); HI=B.HI_S.copy(); LO[6]=0.2; LO[4]=0.45; HI[4]=1.0   # swing >= 0.2 s
def plan_sit(a,hold=1.5):
    ks=B.sit_keys(a); t=ks[-1][0]
    keys=[(tt,q,g,"situp",False) for (tt,q,g) in ks]+[(t+hold,ks[-1][1],ks[-1][2],"hold",False)]
    tr=traj_dict(keys,HP.BAL,HP.Q_LIE0); T=tr['T']
    tr['bal']=np.zeros(T); tr['tilt_lim']=np.full(T,180.0); tr.update(retry_row=-1,retry_max=0,hip_k=0.0)
    return tr
def run_sit(tr,cond,yaw):
    sim=Sim(cond['rand']); rng=np.random.default_rng(cond['seed']); sim.reset_lying(rng,joint_noise=cond['noise'],yaw=yaw)
    mon=H.Monitor(sim,np.ones(29)); pl=Player(tr); pl.start(sim.q(),0.0)
    tilt=[]; vr=[]; cmdv=np.zeros(29); prev=None; qs=[]
    for i in range(tr['T']):
        t=i*0.02; cmd=pl.step(t,sim.q(),sim.dq(),sim.d.qpos[3:7].copy(),sim.gyro())
        if prev is not None: cmdv=np.maximum(cmdv,np.abs(cmd['q']-prev)/0.02)
        prev=cmd['q'].copy()
        H.step_mon(sim,cmd['q'],cmd['kp']/KP0,cmd['kd']/KD0,mon)
        tilt.append(sim.tilt_deg()); vr.append(np.abs(sim.dq())/H.VEL_LIM)
    return np.array(tilt),np.array(vr),cmdv,mon
def cmd_peak(tr):
    q=tr['q_ref']; v=np.abs(np.diff(q,axis=0))*50.0
    return v[50:].max(0)   # skip the start blend second
def ev(args):
    a,cs=args; tr=plan_sit(a); cp=cmd_peak(tr)
    tot=[];inf=[]
    for (c,yaw) in cs:
        tilt,vr,cmdv,mon=run_sit(tr,c,yaw); s=mon.summary()
        win=tilt[-25:]
        pen=2*s['t_floor']+1.5*s['t_clear']+8*s['t_self']+2*max(0,s['arm_t90c_max']-0.6)+6*max(0,float(vr.max())-0.8)+2*max(0,s['wrist_lim_max']-0.6)
        cst=12*float(win.mean())/90+2*float(tilt.min())/90+pen
        tot.append(cst); inf.append((round(float(win.mean())),round(float(tilt.min())),s['t_floor'],s['t_self'],s['arm_t90c_max'],s['min_clear'],round(float(vr.max()),2)))
    tot=np.array(tot)
    cst=float(tot.mean()+0.5*tot.max())+0.5*max(0,float(cp[15:].max())-9.5)
    return cst, inf, float(cp[15:].max())
def conds(n,seed):
    rng=np.random.default_rng(seed); out=[(H.cal_cond({"rand":{},"seed":0,"noise":0.0}),0.0)]
    for _ in range(n-1):
        c=sample_cond(rng); out.append((H.cal_cond(c),float(rng.uniform(-np.pi,np.pi))))
    return out
if __name__=="__main__":
    out=sys.argv[1]; x0=np.clip(np.array(json.load(open(sys.argv[2]))['x'][:13]),LO+1e-3,HI-1e-3); gens=int(sys.argv[3]); sig=float(sys.argv[4])
    u0=(x0-LO)/(HI-LO)
    es=cma.CMAEvolutionStrategy(u0,sig,{'bounds':[0,1],'popsize':24,'seed':3,'verbose':-9})
    cs=conds(4,500); pool=Pool(6); best=(1e9,None); t0=time.time()
    for g in range(gens):
        us=es.ask(); xs=[LO+np.asarray(u)*(HI-LO) for u in us]
        res=pool.map(ev,[(x,cs) for x in xs]); fs=[r[0] for r in res]; es.tell(us,fs)
        k=int(np.argmin(fs))
        if fs[k]<best[0]: best=(fs[k],xs[k]); json.dump({'x':xs[k].tolist(),'cost':fs[k],'inf':res[k][1],'cmdpeak':res[k][2]},open(out,'w'))
        print(g,round(min(fs),3),round(float(np.median(fs)),2),res[k][1],round(res[k][2],1),round(time.time()-t0),flush=True)
