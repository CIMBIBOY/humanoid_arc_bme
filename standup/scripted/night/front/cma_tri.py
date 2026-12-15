"""Round 2: closed-loop CMA of the prone -> all-fours -> tripod entry (arm1 params + tripod move time), strict hand rule. python cma_tri.py gens [seed] [procs]"""
import sys,json; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted')); sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from hf_front import *
import cma, static_gen as SG, cma_arm1 as CA, tripod as TR, stage2 as S
from multiprocessing import Pool
from make_traj import traj_dict
from gsim import PRONE_ANGLES
import hf_plan as HP
from pose_lab import contacts
d2=json.load(open(SG.OUT+'tripod2.json')); XT=np.array(d2['x'])
LO=np.r_[CA.LO,[1.0]]; HI=np.r_[CA.HI,[4.0]]
def keys_from(x):
    ks=CA.keys_from(x[:15]); t3=ks[2][0]
    keys=[(ks[0][0],ks[0][1],ks[0][2]),(ks[1][0],ks[1][1],ks[1][2]),(ks[2][0],ks[2][1],ks[2][2]),(t3+1.5,ks[2][1],ks[2][2])]
    t=t3+1.5; q=ks[2][1]
    qt=mkpose(base=q,**{n:float(v) for (n,_,_,_),v in zip(TR.P,XT)})
    keys+=[(t+float(x[15]),qt,S.G),(t+float(x[15])+2.0,qt,S.G)]
    return keys
def plan(x):
    keys5=[(t,q,g,'tri',False) for (t,q,g) in keys_from(x)]
    tr=traj_dict(keys5,HP.BAL,np.array(PRONE_ANGLES,float)); tr['tilt_lim']=np.full(tr['T'],180.0); return tr
def evaluate(x,cs):
    tr=plan(x); out=[]
    for (c,yaw,kw) in cs:
        r=run_plan(tr,c,yaw,hold=0.0,log=False,**kw); con=contacts(r['sim']); g=TR.geom(r['sim'])
        end=3*(con.get('floor:left_ankle_roll_link',0)<2)+3*('floor:right_knee_link' not in con)+3*(not any('elbow' in k or 'shoulder_yaw' in k for k in con))+10*max(0,abs(g[4])-0.25)+20*max(0,0.28-g[0])+3*(con.get('floor:left_ankle_roll_link',0)<4)+5*max(0,0.9-g[1])
        out.append(dict(tf=float(r['tf_getup']),ts=float(r['ts_getup']),end=end,abort=r['abort'],lift=float(r['liftoff_s'])))
    return out
def cost(a):
    r=evaluate(*a)
    c=np.mean([300*o['tf']+300*o['ts']+o['end']+(10 if o['abort'] else 0)+30*max(0,o['lift']-0.8) for o in r])+0.5*max(300*o['tf']+300*o['ts']+o['end']+30*max(0,o['lift']-0.8) for o in r)
    return float(c),r
if __name__=='__main__':
    gens=int(sys.argv[1]); seed=int(sys.argv[2]) if len(sys.argv)>2 else 1; npr=int(sys.argv[3]) if len(sys.argv)>3 else 6
    base=conds(7,12); rng=np.random.default_rng(5); cs=[]
    for i,(c,y) in enumerate(base):
        kw={}
        if 4<=i<7: c=dict(c); r=dict(c['rand']); r['friction']=float(rng.uniform(0.6,1.0)); c['rand']=r; kw['arm_var']=0.3
        elif i>=7: kw['dy']=0.015*(1 if i%2==0 else -1); kw['kpL']=0.9
        cs.append((c,y,kw))
    x0=np.array(json.load(open(SG.OUT+(sys.argv[4] if len(sys.argv)>4 else 'arm1')+'.json'))['x']); x0=x0 if len(x0)==16 else np.r_[x0,[2.5]]
    es=cma.CMAEvolutionStrategy((x0-LO)/(HI-LO),0.12,{'bounds':[0,1],'popsize':20,'seed':seed,'verbose':-9}); pool=Pool(npr); best=(1e9,)
    for g in range(gens):
        us=es.ask(); xs=[LO+np.asarray(u)*(HI-LO) for u in us]; res=pool.map(cost,[(x,cs) for x in xs]); fs=[r[0] for r in res]; es.tell(us,fs); k=int(np.argmin(fs))
        if fs[k]<best[0]: best=(fs[k],); json.dump({'x':xs[k].tolist(),'cost':fs[k],'per':res[k][1]},open(SG.OUT+(sys.argv[5] if len(sys.argv)>5 else 'tri_entry')+'.json','w'))
        print(g,round(fs[k],2),[round(300*o['tf']+300*o['ts']+o['end'],1) for o in res[k][1]],flush=True)
