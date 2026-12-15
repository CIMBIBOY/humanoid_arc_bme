"""Round 2: closed-loop CMA of the rock-back (tripod -> unloaded elbows -> upright half-kneel), poses interpolated along the kinematic path (kinpath.json) + 6 joint offsets.
Prefix = tri_entry.json. python cma_rock.py gens [seed] [procs] [prefix_json]"""
import sys,json; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted')); sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from hf_front import *
import cma, static_gen as SG, tripod as TR, stage2 as S, cma_tri as CT
from multiprocessing import Pool
from make_traj import traj_dict
from gsim import PRONE_ANGLES, J
import hf_plan as HP
from pose_lab import contacts
PATH=[np.array(p) for p in json.load(open(SG.OUT+'kinpath.json'))['path']]
OFF=[('left_hip_pitch',J['left_hip_pitch']),('left_knee',J['left_knee']),('left_ankle_pitch',J['left_ankle_pitch']),('right_hip_pitch',J['right_hip_pitch']),('waist_pitch',J['waist_pitch']),('sh_pitch',None)]
LO=np.array([0,0,0, 0.6,0.6,0.6]+[-0.3]*6); HI=np.array([10,10,10, 3.0,3.0,3.0]+[0.3]*6)
X0=np.array([2,4,6, 1.5,1.5,1.5]+[0.0]*6)
def pose(s,off):
    s=float(np.clip(s,0,len(PATH)-1)); i=int(min(np.floor(s),len(PATH)-2)); f=s-i
    q=(1-f)*PATH[i]+f*PATH[i+1]
    for (n,j),v in zip(OFF,off):
        if j is None: q[J['left_shoulder_pitch']]+=v; q[J['right_shoulder_pitch']]+=v
        else: q[j]+=v
    return q
def keys_from(x,pre):
    ks=CT.keys_from(np.array(pre)); t=ks[-1][0]; ks=list(ks)
    sim_lo=None
    for k in range(3):
        t+=float(x[3+k]); ks.append((t,pose(x[k],x[6:12]),S.G))
    ks.append((t+2.0,ks[-1][1],S.G)); return ks
def plan(x,pre):
    keys5=[(t,q,g,'rock',False) for (t,q,g) in keys_from(x,pre)]
    tr=traj_dict(keys5,HP.BAL,np.array(PRONE_ANGLES,float)); tr['tilt_lim']=np.full(tr['T'],180.0); return tr
def plan_t0(x,pre):
    return CT.keys_from(np.array(pre))[-1][0]+0.5
def stats(r):
    con=contacts(r['sim']); sm=r['sim']
    bad=[k for k in con if not any(h in k for h in ('left_ankle_roll','right_knee','right_ankle_roll','elbow','shoulder_yaw','right_hip_pitch'))]
    elb=[k for k in con if 'elbow' in k or 'shoulder_yaw' in k]
    return dict(tf=float(r['tf_getup']),ts=float(r['ts_getup']),abort=r['abort'],lift=float(r['liftoff_s']),nfoot=con.get('floor:left_ankle_roll_link',0),knee='floor:right_knee_link' in con,
                bad=len(bad),elb=len(elb),tilt=float(sm.tilt_deg()),z=float(sm.pelvis_z()),con=sorted(con))
def cost(a):
    x,pre,cs=a; tr=plan(np.asarray(x),pre); out=[]
    for (c,yaw,kw) in cs:
        r=run_plan(tr,c,yaw,hold=0.0,log=True,**kw); s=stats(r); trk=int(plan_t0(x,pre)/0.02); zl=r['L']['z']; s['zmin']=float(zl[trk:].min()) if len(zl)>trk else 0.0
        s['c']=300*s['tf']+300*s['ts']+3*(s['nfoot']<4)+3*(not s['knee'])+5*s['bad']+(10 if s['abort'] else 0)+0.08*max(0,s['tilt']-35)+2*min(s['elb'],1)+10*max(0,0.25-s['z'])+30*max(0,s['lift']-0.8)+20*max(0,0.33-s['zmin'])
        out.append(s)
    cs_=[o['c'] for o in out]
    return float(np.mean(cs_)+0.5*max(cs_)),out
def cond_set():
    base=conds(7,12); rng=np.random.default_rng(5); cs=[]
    for i,(c,y) in enumerate(base):
        kw={}
        if 4<=i<7: c=dict(c); r=dict(c['rand']); r['friction']=float(rng.uniform(0.6,1.0)); c['rand']=r; kw['arm_var']=0.3
        elif i>=7: kw['dy']=0.015*(1 if i%2==0 else -1); kw['kpL']=0.9
        cs.append((c,y,kw))
    return cs
if __name__=='__main__':
    gens=int(sys.argv[1]); seed=int(sys.argv[2]) if len(sys.argv)>2 else 1; npr=int(sys.argv[3]) if len(sys.argv)>3 else 6
    pre=json.load(open(SG.OUT+(sys.argv[4] if len(sys.argv)>4 else 'tri_entry')+'.json'))['x']; cs=cond_set()
    es=cma.CMAEvolutionStrategy((X0-LO)/(HI-LO),0.3,{'bounds':[0,1],'popsize':20,'seed':seed,'verbose':-9}); pool=Pool(npr); best=(1e9,)
    for g in range(gens):
        us=es.ask(); xs=[LO+np.asarray(u)*(HI-LO) for u in us]; res=pool.map(cost,[(x,pre,cs) for x in xs]); fs=[r[0] for r in res]; es.tell(us,fs); k=int(np.argmin(fs))
        if fs[k]<best[0]: best=(fs[k],); json.dump({'x':xs[k].tolist(),'pre':pre,'cost':fs[k],'per':res[k][1]},open(SG.OUT+'rock.json','w'),default=str)
        o=res[k][1]; print(g,round(fs[k],2),[round(v['c'],1) for v in o],'tilt',[round(v['tilt']) for v in o],'z',round(np.mean([v['z'] for v in o]),2),flush=True)
