"""FALLBACK: hands-free roll prone -> supine. 3 keys of 21 joint params + timings. python cma_roll.py gens [seed] [procs]"""
import sys,json; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted')); sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from hf_front import *
from gsim import KP0
import static_gen as SG
import cma
from multiprocessing import Pool
G=gains(arm=3.0,leg=2.0,waist=4.0)
NAMES=[('left_hip_pitch',-2.0,0.5),('left_hip_roll',-0.5,2.0),('left_hip_yaw',-1.0,1.0),('left_knee',0.0,2.5),('left_ankle_pitch',-0.8,0.5),
       ('right_hip_pitch',-2.0,0.5),('right_hip_roll',-2.0,0.5),('right_hip_yaw',-1.0,1.0),('right_knee',0.0,2.5),('right_ankle_pitch',-0.8,0.5),
       ('waist_yaw',-2.0,2.0),('waist_roll',-0.26,0.26),('waist_pitch',-0.24,0.24),
       ('left_shoulder_pitch',-2.5,1.5),('left_shoulder_roll',-0.5,1.8),('left_shoulder_yaw',-1.0,1.5),('left_elbow',-0.8,2.0),
       ('right_shoulder_pitch',-2.5,1.5),('right_shoulder_roll',-1.8,0.5),('right_shoulder_yaw',-1.5,1.0),('right_elbow',-0.8,2.0)]
NK=3; NP=len(NAMES)
LO=np.r_[np.tile([n[1] for n in NAMES],NK),[0.5]*NK,[0.3]*NK,[0.6]]; HI=np.r_[np.tile([n[2] for n in NAMES],NK),[2.5]*NK,[2.0]*NK,[2.5]]
import hf_plan as HP
from player_core import load_traj
_B=load_traj(str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/traj/getup_candA9.npz')); HP.Q_LIE_BACK=_B['q_ref'][0].copy(); HP.G_LIE_BACK=_B['kp'][0]/KP0
def keys_from(x):
    keys=[]; t=0.0; q=np.zeros(29)
    q0=mkpose(base=None,**{})
    for j in range(NK):
        ov={n:float(v) for (n,lo,hi),v in zip(NAMES,x[j*NP:(j+1)*NP])}
        q=mkpose(base=q,**ov); mv,dw=x[NK*NP+j],x[NK*NP+NK+j]
        t+=float(mv); keys.append((t,q,G)); t+=float(dw); keys.append((t,q,G))
    # join to the back plan's first row (supine lying pose, its gains), then 1 s hold
    t+=float(x[NK*NP+2*NK]); keys.append((t,HP.Q_LIE_BACK,HP.G_LIE_BACK)); keys.append((t+1.0,HP.Q_LIE_BACK,HP.G_LIE_BACK))
    return keys
def evaluate(x,cs,sheet=None):
    """closed loop through the Player (its leg-tracking guard and clamps apply): roll plan only, from the prone start"""
    from make_traj import traj_dict
    from gsim import PRONE_ANGLES
    keys=keys_from(x); keys5=[(t,q,g,'roll',False) for (t,q,g) in keys]
    tr=traj_dict(keys5,HP.BAL,np.array(PRONE_ANGLES,float)); tr['tilt_lim']=np.full(tr['T'],180.0)
    out=[]
    for (c,yaw,kw) in cs:
        r=run_plan(tr,c,yaw,hold=0.3,log=True,**kw)
        gx=np.array(r['L']['gx']); gtail=float(gx[-50:].max()) if len(gx)>=50 else 1.0
        out.append(dict(gx=gtail,tf=float(r['tf_getup']),ts=float(r['ts_getup']),abort=r['abort'],taumax=float(r['tau_peak']),z=float(r['z_end']),clear=float(r['min_clear']),lift=float(r['liftoff_s'])))
    return out
def cost(x,cs):
    r=evaluate(x,cs)
    c=np.mean([ 6*(o['gx']+1.0)+300*o['tf']+300*o['ts']+(10 if o['abort'] else 0)+30*max(0.0,o['lift']-0.6) for o in r])+0.5*max(6*(o['gx']+1.0)+10*bool(o['abort']) for o in r)
    return float(c),r
def ev(a): return cost(*a)
if __name__=='__main__':
    gens=int(sys.argv[1]); seed=int(sys.argv[2]) if len(sys.argv)>2 else 1; npr=int(sys.argv[3]) if len(sys.argv)>3 else 6
    base=conds(int(sys.argv[5]) if len(sys.argv)>5 else 7,12); rng=np.random.default_rng(5); cs=[]
    for i,(c,y) in enumerate(base):                      # training mix (seed != 101): 4 plain, 4 friction 0.6-1.0 + arm pose variation, 4 torso-COM shift + weaker left leg
        kw={}
        if 4<=i<7:
            c=dict(c); r=dict(c['rand']); r['friction']=float(rng.uniform(0.6,1.0)); c['rand']=r; kw['arm_var']=0.3
        elif i>=7:
            kw['dy']=0.015*(1 if i%2==0 else -1); kw['kpL']=0.9
        cs.append((c,y,kw))
    x0=np.r_[np.tile([ (lo+hi)/2 for _,lo,hi in NAMES],NK),[1.0]*NK,[0.5]*NK,[1.5]]
    if len(sys.argv)>4: xo=np.array(json.load(open(SG.OUT+'roll5.json'))['x']); x0=xo
    es=cma.CMAEvolutionStrategy((x0-LO)/(HI-LO),0.3 if len(sys.argv)<=4 else 0.1,{'bounds':[0,1],'popsize':20,'seed':seed,'verbose':-9}); pool=Pool(npr); best=(1e9,None)
    for g in range(gens):
        us=es.ask(); xs=[LO+np.asarray(u)*(HI-LO) for u in us]; res=pool.map(ev,[(x,cs) for x in xs]); fs=[r[0] for r in res]; es.tell(us,fs); k=int(np.argmin(fs))
        if fs[k]<best[0]: best=(fs[k],xs[k]); json.dump({'x':xs[k].tolist(),'cost':fs[k],'per':res[k][1]},open(SG.OUT+('roll2.json' if len(sys.argv)>4 else 'roll.json'),'w'))
        print(g,round(fs[k],2),[round(o['gx'],2) for o in res[k][1]],[round(o['tf']+o['ts'],2) for o in res[k][1]],flush=True)
