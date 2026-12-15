"""Stage-wise CMA for the prone get-up keyframes (dynamic rollouts from the prone start).
A plan = list of stages; each stage = (name, joint-overrides params, duration, dwell). The previous stages are fixed (stage json files).
python stage_cma.py STAGE gens [seed]"""
import sys,json,time,os
HR=str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted')
sys.path.insert(0,HR); sys.path.insert(0,HR+'/night/front')
from hf_front import *
import static_gen as SG
from pose_lab import contacts
import hf_plan as HP
import cma
from multiprocessing import Pool
OUT=SG.OUT
G=gains(arm=3.0,leg=2.0,waist=4.0)

def static_q(kind):
    return SG.build(kind,np.array(json.load(open(OUT+kind+'.json'))['x']))

# stage parameter definitions: list of (joint name or sym name, lo, hi)
PDEF={
 'hk':[('left_hip_pitch',-2.5,-1.0),('left_hip_roll',-0.3,1.0),('left_knee',0.8,2.88),('left_ankle_pitch',-0.87,0.4),('right_hip_pitch',-2.5,-0.8),('right_knee',0.8,2.88),
       ('right_ankle_pitch',-0.87,0.5),('waist_pitch',-0.24,0.24),('shoulder_pitch',-2.6,0.5),('shoulder_roll',0.0,1.5),('shoulder_yaw',-1.0,1.5),('elbow',-1.0,2.0)],
 'sq':[('hip_pitch',-2.53,-1.2),('hip_roll',-0.2,1.0),('knee',1.0,2.88),('ankle_pitch',-0.87,0.3),('waist_pitch',-0.24,0.24),('shoulder_pitch',-2.6,0.5),('shoulder_roll',0.0,1.5),
       ('shoulder_yaw',-1.0,1.5),('elbow',-1.0,2.0)],
 'rel1':[('hip_pitch',-2.53,-1.2),('hip_roll',-0.2,1.0),('knee',1.0,2.88),('ankle_pitch',-0.87,0.3),('waist_pitch',-0.24,0.24),('shoulder_pitch',-2.6,0.5),('shoulder_roll',0.0,1.5),
       ('shoulder_yaw',-1.0,1.5),('elbow',-1.0,2.0)],
 'rel':[('hip_pitch',-2.53,-1.2),('knee',1.0,2.88),('ankle_pitch',-0.87,0.3),('waist_pitch',-0.24,0.24),('shoulder_pitch',-2.6,1.0),('shoulder_roll',0.0,1.5),('elbow',-1.0,2.0)],
}
def stage_keys(prefix,tprev,qprev,stage,x):
    if stage=='rel1':
        P=PDEF[stage]; ov={n:float(v) for (n,lo,hi),v in zip(P,x[:len(P)])}
        q=mkpose(base=qprev,**ov); t1=tprev+float(x[len(P)]); t2=t1+float(x[len(P)+1])
        return prefix+[(t1,q,G),(t2,q,G)], t2, q
    if stage=='rel':
        P=PDEF[stage]; ov={n:float(v) for (n,lo,hi),v in zip(P,x[:len(P)])}
        qm=mkpose(base=qprev,**ov); t1=tprev+float(x[len(P)]); t2=t1+float(x[len(P)+1])
        gsq=HP.KP_SQ.copy()
        return prefix+[(t1,qm,G),(t2,HP.Q_SQ.copy(),gsq),(t2+1.5,HP.Q_SQ.copy(),gsq)], t2+1.5, HP.Q_SQ.copy()
    """prefix keys + this stage: q = qprev with overrides from x; time = duration x[-2], dwell x[-1]"""
    P=PDEF[stage]; ov={n:float(v) for (n,lo,hi),v in zip(P,x[:len(P)])}
    q=mkpose(base=qprev,**ov)
    t1=tprev+float(x[len(P)]); t2=t1+float(x[len(P)+1])
    return prefix+[(t1,q,G),(t2,q,G)], t2, q

def end_state(sim):
    fc=contacts(sim); return fc

def cost_stage(stage,sim,mon,L,tprev):
    fc=contacts(sim); z=sim.pelvis_z(); s=mon.summary()
    dz=abs(L['z'][-1]-L['z'][-25]); tl=sim.tilt_deg()
    hand_pen=2*(L['tf'][-1]-L['tf'][min(len(L['tf'])-1,int(tprev/0.02))])+2*(L['ts'][-1]-L['ts'][min(len(L['ts'])-1,int(tprev/0.02))])
    tau=np.abs(np.array(L['tau'])[int(tprev/0.02):])/EFF
    pen=0.0
    has=lambda n: any(n in k for k in fc)
    arm=int(has('shoulder_yaw'))+int(has('elbow'))
    if stage=='hk':
        pen+=3*(1-has('left_ankle_roll'))+3*has('left_knee')+3*(1-has('right_knee'))+2*(1-arm)
        pen+=-6*min(z,0.40)
    elif stage=='sq':
        pen+=3*(1-has('left_ankle_roll'))+3*(1-has('right_ankle_roll'))+3*has('knee')+2*(1-arm)
        pen+=-6*min(z,0.42)
    elif stage=='rel1':
        d=sim.d; m=sim.m
        h=d.xpos[m.body('torso_link').id]-d.xpos[sim.pelvis]; h[2]=0; h/=np.linalg.norm(h)
        fx=0.5*((d.xpos[m.body('left_ankle_roll_link').id]+d.xpos[m.body('right_ankle_roll_link').id])@h)
        comx=sim.com()@h; ex=comx-fx
        pen+=3*(1-has('left_ankle_roll'))+3*(1-has('right_ankle_roll'))+3*has('knee')+2*(1-arm)+25*max(0,ex-0.03)+3*(z<0.34)-5*min(z,0.45)
    elif stage=='rel':
        pen+=3*(1-has('left_ankle_roll'))+3*(1-has('right_ankle_roll'))+3*has('knee')+4*arm+3*(z<0.27)+0.05*max(0,abs(tl-22)-15)
        pen+=-4*min(z,0.30)
    bad=[k for k in fc if any(h in k for h in ('hand','wrist_pitch','wrist_yaw','torso','pelvis','hip'))]
    pen+=2*len(bad)+15*dz+2*max(0,float(tau[:,15:29].max())-0.6)+2*max(0,float(tau[:,:15].max())-0.85)+ 20*max(0,0.03-s['min_clear'])*0
    return pen+hand_pen

def make_prefix():
    import cma_arm1 as CA
    x=np.array(json.load(open(OUT+'arm1.json'))['x'])
    keys=CA.keys_from(x); t=keys[-1][0]; keys=keys[:3]+[(t,keys[-1][1],G)]
    return keys,t,keys[-1][1]

def prefix_for(stage):
    keys,t,q=make_prefix()
    order=['hk','sq','rel1','rel']
    for s in order:
        if s==stage: break
        x=np.array(json.load(open(OUT+'stage_'+s+'.json'))['x'])
        keys,t,q=stage_keys(keys,t,q,s,x)
    return keys,t,q

def ev(args):
    stage,x,cs=args
    keys0,t0,q0=prefix_for(stage)
    keys,tend,_=stage_keys(keys0,t0,q0,stage,np.asarray(x))
    out=[]
    for (c,yaw) in cs:
        sim,mon,L=rollout_keys(keys,c,yaw,log=True)
        out.append(cost_stage(stage,sim,mon,L,t0))
    out=np.array(out)
    return float(out.mean()+0.5*out.max()), [round(float(o),2) for o in out]

if __name__=='__main__':
    stage=sys.argv[1]; gens=int(sys.argv[2]); seed=int(sys.argv[3]) if len(sys.argv)>3 else 1
    P=PDEF[stage]; LO=np.array([p[1] for p in P]+[0.8,0.3]); HI=np.array([p[2] for p in P]+[4.0,3.0])
    if stage=='rel1':
        qs=static_q('sqfa'); x0=np.array([qs[J[n]] if n in J else qs[J['left_'+n]] for n,_,_ in P]+[2.5,1.0])
    elif stage=='rel':
        qs=HP.Q_SQ.copy(); qs[J['left_shoulder_pitch']]=-2.0; qs[J['right_shoulder_pitch']]=-2.0; qs[J['left_elbow']]=-0.3; qs[J['right_elbow']]=-0.3
        qs[J['left_hip_pitch']]=-2.4; qs[J['right_hip_pitch']]=-2.4
        x0=np.array([qs[J[n]] if n in J else qs[J['left_'+n]] for n,_,_ in P]+[2.5,2.5])
    else:
        ks={'hk':'hkfa','sq':'sqfa'}[stage]; qs=static_q(ks)
        x0=np.array([qs[J[n]] if n in J else qs[J['left_'+n]] for n,_,_ in P]+[2.5,1.0])
    x0=np.clip(x0,LO+1e-3,HI-1e-3)
    cs=conds(101,5)
    es=cma.CMAEvolutionStrategy((x0-LO)/(HI-LO),0.15,{'bounds':[0,1],'popsize':24,'seed':seed,'verbose':-9}); pool=Pool(6); best=(1e9,None)
    for g in range(gens):
        us=es.ask(); xs=[LO+np.asarray(u)*(HI-LO) for u in us]; res=pool.map(ev,[(stage,x,cs) for x in xs]); fs=[r[0] for r in res]; es.tell(us,fs); k=int(np.argmin(fs))
        if fs[k]<best[0]: best=(fs[k],xs[k]); json.dump({'x':xs[k].tolist(),'cost':fs[k],'per':res[k][1]},open(OUT+'stage_'+stage+'.json','w'))
        print(g,round(fs[k],2),res[k][1],flush=True)
