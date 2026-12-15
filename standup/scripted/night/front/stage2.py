"""Stage-wise CMA, kneeling route. Chain: A (arm choreography + all-fours, arm1.json) -> k1 (upright kneel) -> k2 (shift onto one leg)
-> k3 (swing the other foot forward and plant: half-kneel) -> k4 (lunge) ...
python stage2.py STAGE gens [seed [popsize]]"""
import sys,json,os
HR=str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted')
sys.path.insert(0,HR); sys.path.insert(0,HR+'/night/front')
from hf_front import *
import static_gen as SG
from pose_lab import contacts
import cma
import hf_plan as HP
from multiprocessing import Pool
OUT=SG.OUT
G=gains(arm=3.0,leg=2.0,waist=4.0)
ORDER=['k1','k2','q3','k4']
ROUTE_A=['h1','u1','u2','u3']
ROUTE_T=['t1','t2','t3','t4']      # round 2: forearm tripod route: arm1 -> t1 (tripod, foot planted far ahead) -> t2 (rock back, elbows unload) -> ...
import tripod as TR
LEGS_T=[(n,lo,hi) for (n,lo,hi,_) in TR.P[:10]]
ARMS_T=[(n,lo,hi) for (n,lo,hi,_) in TR.P[10:]]      # elbow-supported half-kneel route: arm1 -> h1 (hkf) -> u1 (hk) -> ...
ARMS=[('shoulder_pitch',-2.6,1.0),('shoulder_roll',0.0,1.5),('elbow',-1.0,2.0),('wrist_pitch',-1.5,1.5),('shoulder_yaw',-1.0,1.5)]
ARMS3=[('shoulder_pitch',-2.6,1.0),('shoulder_roll',0.0,1.5),('elbow',-1.0,2.0)]     # h1 json was optimised with these
LEGS_SYM=[('hip_pitch',-2.53,0.5),('knee',0.0,2.88),('ankle_pitch',-0.87,0.52),('waist_pitch',-0.24,0.24)]
LEGS_LR=[('left_hip_pitch',-2.53,0.5),('left_hip_roll',-0.3,0.8),('left_knee',0.0,2.88),('left_ankle_pitch',-0.87,0.52),
         ('right_hip_pitch',-2.53,0.5),('right_hip_roll',-0.8,0.3),('right_knee',0.0,2.88),('right_ankle_pitch',-0.87,0.52),('waist_roll',-0.26,0.26),('waist_pitch',-0.24,0.24)]
# stage -> list of keys; each key = list of (name,lo,hi); a timing pair (move, dwell) per key is appended to x
KEYS={
 'h1':[LEGS_LR+ARMS3+[('shoulder_yaw',-1.0,1.5)]],
 'u1':[LEGS_LR+ARMS, LEGS_LR+ARMS, LEGS_LR+ARMS],
 'u2':[LEGS_LR+ARMS, LEGS_LR+ARMS],
 'k1':[LEGS_SYM+ARMS, LEGS_SYM+ARMS],
 'k2':[LEGS_SYM+ARMS],
 'k3':[LEGS_LR+ARMS, LEGS_LR+ARMS, LEGS_LR+ARMS],
 'k4':[LEGS_LR+ARMS, LEGS_LR+ARMS],
 't1':[LEGS_T+ARMS_T, LEGS_T+ARMS_T],
 'q3':[LEGS_SYM+ARMS+[('shoulder_yaw',-1.0,1.5)], LEGS_SYM+ARMS+[('shoulder_yaw',-1.0,1.5)]],
}
# k3: roll feedback (opt-in Player fb_*): gains on waist roll, right hip roll, left hip roll (per rad of pelvis roll) and kd/k ratio
EXTRA={'q3':([0.8],[4.0],[2.0]),'k3':([-3,-3,-3,0.0],[3,3,3,0.4],[0.0,0.0,0.0,0.1])}
def nparam(stage): return sum(len(k) for k in KEYS[stage])+2*len(KEYS[stage])+(len(EXTRA[stage][0]) if stage in EXTRA else 0)
def bounds(stage):
    lo=[];hi=[]
    for k in KEYS[stage]:
        lo+= [b[1] for b in k]; hi+=[b[2] for b in k]
    for _ in KEYS[stage]: lo+=[0.6,0.2]; hi+=[4.0,2.0]
    if stage in EXTRA: lo+=EXTRA[stage][0]; hi+=EXTRA[stage][1]
    return np.array(lo),np.array(hi)
def stage_keys(prefix,tprev,qprev,stage,x):
    keys=list(prefix); q=qprev; t=tprev; i=0; nk=len(KEYS[stage]); npar=sum(len(k) for k in KEYS[stage])
    for j,kd in enumerate(KEYS[stage]):
        ov={n:float(v) for (n,lo,hi),v in zip(kd,x[i:i+len(kd)])}; i+=len(kd)
        q=mkpose(base=q,**ov); mv,dw=x[npar+2*j],x[npar+2*j+1]
        t+=float(mv); keys.append((t,q,G)); t+=float(dw); keys.append((t,q,G))
    if stage=='q3':      # last key = v9 hands-free squat pose with its gains, hold 1.5 s
        t+=float(x[npar+2*nk]); gsq=HP.KP_SQ.copy(); q=HP.Q_SQ.copy(); keys.append((t,q,gsq)); t+=1.5; keys.append((t,q,gsq))
    return keys,t,q
def fb_from(stage,x,t0,tend):
    if stage not in ('k3',): return None
    e=np.asarray(x)[nparam(stage)-len(EXTRA[stage][0]):]; vec=np.zeros(29); vec[J['waist_roll']]=e[0]; vec[J['right_hip_roll']]=e[1]; vec[J['left_hip_roll']]=e[2]
    return dict(t0=t0,t1=tend,k=1.0,kd=float(e[3]),cap=0.2,vec=vec)
def make_prefix():
    import cma_arm1 as CA
    x=np.array(json.load(open(OUT+'arm1.json'))['x'])
    keys=CA.keys_from(x); t=keys[-1][0]; keys=keys[:3]+[(t,keys[-1][1],G)]
    return keys,t,keys[-1][1]
def prefix_for(stage):
    keys,t,q=make_prefix()
    for s in (ROUTE_T if stage in ROUTE_T else ROUTE_A if stage in ROUTE_A else ORDER):
        if s==stage: break
        x=np.array(json.load(open(OUT+'stg_'+s+'.json'))['x']); keys,t,q=stage_keys(keys,t,q,s,x)
    return keys,t,q
def torque_pen(L,t0,a=0.6,l=0.85):
    tau=np.abs(np.array(L['tau'])[int(t0/0.02):])/EFF
    return 2*max(0,float(tau[:,15:29].max())-a)+2*max(0,float(tau[:,:15].max())-l)
def cost_stage(stage,sim,mon,L,t0):
    fc=contacts(sim); z=sim.pelvis_z(); s=mon.summary(); tl=sim.tilt_deg(); dz=abs(L['z'][-1]-L['z'][-25])
    i0=min(len(L['tf'])-1,int(t0/0.02))
    hand=8*(L['tf'][-1]-L['tf'][i0])+8*(L['ts'][-1]-L['ts'][i0])
    def want(S): return 3*len(set(fc)^{'floor:'+n+'_link' for n in S})
    bad=[k for k in fc if any(h in k for h in ('hand','wrist_pitch','wrist_yaw','torso','pelvis','hip'))]
    has=lambda n: any(n in k for k in fc)
    arm=int(has('shoulder_yaw'))+int(has('elbow'))
    if stage=='h1':
        d=sim.d; m=sim.m; hh=d.xpos[m.body('torso_link').id]-d.xpos[sim.pelvis]; hh[2]=0; hh/=np.linalg.norm(hh)
        dx=((d.xpos[m.body('left_ankle_roll_link').id]-d.xpos[m.body('right_knee_link').id])@hh)
        pen=20*max(0,abs(dx)-0.04)+3*(1-has('left_ankle_roll'))+3*has('left_knee')+3*(1-has('right_knee'))+2*(1-min(arm,1))+2*len(bad)-6*min(z,0.40)
        return pen+hand+15*dz+torque_pen(L,t0)
    if stage=='u1':
        pen=3*(1-has('left_ankle_roll'))+3*has('left_knee')+3*(1-has('right_knee'))+4*arm+2*len(bad)-8*min(z,0.50)+0.08*max(0,tl-20)+0.05*max(0,float(np.max(np.array(L['tilt'][i0:])))-135)
        return pen+hand+25*dz+torque_pen(L,t0)
    if stage=='k1':   # all-fours -> seiza (sitting on the heels, torso upright, hands free)
        pen=3*(2-sum(1 for k in fc if 'knee' in k))+3*arm+3*len(bad)-6*min(z,0.34)+0.08*max(0,tl-12)
        return pen+hand+25*dz+torque_pen(L,t0)
    if stage=='t1':   # all-fours -> forearm tripod: left foot flat far ahead, right elbow + knee down
        xf,nz,xk,xel,roll,yf=TR.geom(sim)
        pen=3*(fc.get('floor:left_ankle_roll_link',0)<4)+10*max(0,0.97-nz)+3*(1-has('right_knee'))+3*(1-has('right_elbow'))+2*len([k for k in fc if any(h in k for h in ('hand','wrist','torso','pelvis','hip','left_knee','right_ankle'))])+30*max(0,0.30-xf)+10*max(0,abs(roll)-0.25)+10*max(0,0.12-yf)+10*max(0,yf-0.4)
        return pen+hand+25*dz+torque_pen(L,t0)
    if stage=='q3':   # kneel -> hands-free squat on both feet (Q_SQ, v9)
        pen=want(['left_ankle_roll','right_ankle_roll'])+3*len(bad)-6*min(z,0.31)+0.08*max(0,abs(tl-22)-14)+0.1*max(0,float(np.max(np.array(L['tilt'][i0:])))-60)
        return pen+hand+25*dz+torque_pen(L,t0)
    if stage=='k2':   # seiza -> upright kneel, hands free
        pen=want(['left_knee','right_knee','left_ankle_roll','right_ankle_roll'])+3*arm-6*min(z,0.5)+0.08*max(0,tl-8)
    elif stage=='k3':  # kneel -> half-kneel (left foot planted, right knee down), with roll feedback
        pen=want(['left_ankle_roll','right_knee','right_ankle_roll'])+3*arm-6*min(z,0.5)+0.08*max(0,tl-20)+0.15*max(0,float(np.max(L['tilt'][i0:]))-30)
    elif stage=='k4':
        pen=want(['left_ankle_roll','right_ankle_roll'])-6*min(z,0.7)+0.08*max(0,tl-20)
    return pen+hand+25*dz+torque_pen(L,t0)
def ev(args):
    stage,x,cs=args
    keys0,t0,q0=prefix_for(stage); keys,tend,_=stage_keys(keys0,t0,q0,stage,np.asarray(x))
    out=[]
    for (c,yaw) in cs:
        sim,mon,L=rollout_keys(keys,c,yaw,log=True,fb=fb_from(stage,x,t0,tend))
        out.append(cost_stage(stage,sim,mon,L,t0))
    out=np.array(out)
    return float(out.mean()+0.5*out.max()),[round(float(o),2) for o in out]
def static_x0(stage,qprev):
    """initial guess: stage-final static pose where available, else the previous pose"""
    if stage=='t1':
        d=json.load(open(OUT+'tripod2.json')); qq=TR.build(np.array(d['x']))
        return [float(qq[J[n]]) for k in KEYS[stage] for (n,lo,hi) in k]
    st={'h1':'hkf','u1':'hk','u2':'lunge','k1':'seiza','k2':'kneel','k3':'hk','k4':'lunge','q3':'kneel'}[stage]
    q=SG.build(st,np.array(json.load(open(OUT+st+'.json'))['x']))
    # static kinds only set some joints (others 0) -> use q for names in the key, previous elsewhere
    x=[]
    for k in KEYS[stage]:
        for n,lo,hi in k:
            v=q[J[n]] if n in J else q[J['left_'+n]]
            x.append(float(v))
    return x
if __name__=='__main__':
    stage=sys.argv[1]; gens=int(sys.argv[2]); seed=int(sys.argv[3]) if len(sys.argv)>3 else 1; pop=int(sys.argv[4]) if len(sys.argv)>4 else 24
    LO,HI=bounds(stage); keys0,t0,q0=prefix_for(stage)
    xs0=static_x0(stage,q0)
    npar=sum(len(k) for k in KEYS[stage]); nk=len(KEYS[stage])
    # key j: first keys = midway between previous pose and the target (for 2-key stages), last key = static target
    x0=[]; i=0
    for j,k in enumerate(KEYS[stage]):
        tgt=xs0[i:i+len(k)] if j==nk-1 else [(b+(a-b)*(j+1)/nk) for a,b in zip(xs0[i:i+len(k)],[ (q0[J[n]] if n in J else q0[J['left_'+n]]) for n,_,_ in k])]
        x0+=tgt; i+=len(k)
    x0+=[2.0,0.8]*nk
    if stage in EXTRA: x0+=EXTRA[stage][2]
    if len(sys.argv)>5 and sys.argv[5]=='resume': x0=json.load(open(OUT+'stg_'+stage+'.json'))['x']
    if len(sys.argv)>5 and sys.argv[5]=='resume_old3':      # old json had 3 arm params per key (no wrist_pitch / shoulder_yaw): pad with the previous pose values
        xo=json.load(open(OUT+'stg_'+stage+'_v1.json'))['x']; no=7; x0=[]
        for j in range(nk):
            x0+=list(xo[j*no:(j+1)*no])+[float(q0[J['left_wrist_pitch']]),float(q0[J['left_shoulder_yaw']])]
        x0+=list(xo[no*nk:])
    x0=np.clip(np.array(x0),LO+1e-3,HI-1e-3)
    cs=conds(101,5)
    es=cma.CMAEvolutionStrategy((x0-LO)/(HI-LO),0.08 if (len(sys.argv)>5 and sys.argv[5].startswith('resume')) else 0.15,{'bounds':[0,1],'popsize':pop,'seed':seed,'verbose':-9}); pool=Pool(6); best=(1e9,None)
    for g in range(gens):
        us=es.ask(); xs=[LO+np.asarray(u)*(HI-LO) for u in us]; res=pool.map(ev,[(stage,x,cs) for x in xs]); fs=[r[0] for r in res]; es.tell(us,fs); k=int(np.argmin(fs))
        if fs[k]<best[0]: best=(fs[k],xs[k]); json.dump({'x':xs[k].tolist(),'cost':fs[k],'per':res[k][1]},open(OUT+'stg_'+stage+'.json','w'))
        print(g,round(fs[k],2),res[k][1],flush=True)
