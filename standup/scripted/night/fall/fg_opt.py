"""CMA-ES of the reflex pose + gains of one direction class. usage: python fg_opt.py f|b|s [--gens 30 --pop 12 --items 24 --procs 5]"""
import sys, json, argparse, time; sys.path.insert(0,'.'); sys.path.insert(0,'../..')
from fg_eval import *
from fall_guard import build_pose, _arm, mirror_arm, mirror_pose, default_poses, default_cfg
import cma
import os
TRAIN=json.load(open(str(HERE/os.environ.get('FG_TRAIN','train.json'))))
# (name, lo, hi, init)
SPEC={

 'f':[('hip_p',-2.0,-0.3,-1.0),('knee',0.6,2.4,1.3),('ank_p',-0.87,0.3,-0.4),('waist_p',-0.2,0.2,0.1),('sh_p',-3.1,0.6,-2.0),('sh_r',0.0,1.7,1.2),('sh_y',-1.8,1.8,1.2),
      ('el',-1.0,2.09,0.0),('wr',-1.0,1.0,0.0),('wp',-1.0,1.0,0.0),('kp_leg',0.4,1.0,1.0),('kp_leg_land',0.05,1.0,0.4),('kp_arm',0.3,1.2,1.0),('land_tilt',30,75,55)],
 'b':[('hip_p',-2.0,-0.3,-1.3),('knee',0.6,2.4,1.7),('ank_p',-0.87,0.3,-0.5),('waist_p',-0.2,0.2,0.2),('sh_p',-2.4,0.5,-1.3),('sh_r',0.0,1.6,0.9),('sh_y',-1.0,1.0,0.0),
      ('el',-0.5,2.0,0.4),('wr',-1.0,1.0,0.0),('wp',-1.0,1.0,0.0),('kp_leg',0.4,1.0,1.0),('kp_leg_land',0.05,1.0,0.4),('kp_arm',0.3,1.2,1.0),('land_tilt',30,75,55)],
 's':[('hip_p',-2.0,-0.3,-0.9),('knee',0.6,2.4,1.3),('ank_p',-0.87,0.3,-0.4),('hip_r',-0.3,0.5,0.0),('waist_r',-0.2,0.2,0.0),
      ('Lsp',-3.1,0.6,-2.0),('Lsr',0.0,2.0,0.2),('Lsy',-1.8,1.8,-1.2),('Lel',-1.0,2.09,0.25),
      ('Rsp',-3.1,0.6,-2.0),('Rsr',0.0,2.0,0.2),('Rsy',-1.8,1.8,-1.2),('Rel',-1.0,2.09,0.25),
      ('kp_leg',0.4,1.0,1.0),('kp_leg_land',0.05,1.0,0.4),('kp_arm',0.3,1.2,1.0),('land_tilt',30,75,55),
      ('waist_p',-0.2,0.2,0.0),('Lwr',-1.0,1.0,0.0),('Lwp',-1.0,1.0,0.0),('Rwr',-1.0,1.0,0.0),('Rwp',-1.0,1.0,0.0)],
}
SPEC['fl']=[tuple(x) for x in SPEC['s']]
SPEC['bl']=[tuple(x) for x in SPEC['s']]
CIDX={'f':0,'fl':1,'s':2,'bl':3,'b':4}
MIRR={'fl':7,'s':6,'bl':5}
def pose_of(cls,v):
    d=dict(zip([n for n,*_ in SPEC[cls]],v))
    if cls in ('f','b'):
        leg=np.array([d['hip_p'],0,0,d['knee'],d['ank_p'],0]); arm=_arm(d['sh_p'],d['sh_r'],d['sh_y'],d['el'],d['wr'],d['wp'],0.0)
        p=build_pose(leg,leg.copy(),np.array([0,0,d['waist_p']]),arm,mirror_arm(arm))
    else:
        leg=np.array([d['hip_p'],d['hip_r'],0,d['knee'],d['ank_p'],0]); legR=leg*np.array([1,-1,-1,1,1,-1])
        L=_arm(d['Lsp'],d['Lsr'],d['Lsy'],d['Lel'],d['Lwr'],d['Lwp']); R=mirror_arm(_arm(d['Rsp'],d['Rsr'],d['Rsy'],d['Rel'],d['Rwr'],d['Rwp']))
        p=build_pose(leg,legR,np.array([0,d['waist_r'],d['waist_p']]),L,R)
    g=[d['kp_leg'],d['kp_leg_land'],d['kp_arm'],d['land_tilt']]
    return p,g
def spec_with(poses_by_cls,gains_by_cls):
    """poses_by_cls: {'f':vec,'b':vec,'s':vec} -> guard spec (4 classes, right = mirror of left)."""
    P=default_poses(); G=[[1.0,0.35,1.0,55.0]]*8
    P=[p.copy() for p in P]; G=[list(g) for g in G]
    for cls,(p,g) in poses_by_cls.items():
        i=CIDX[cls]; P[i]=p; G[i]=list(g)
        if cls in MIRR: P[MIRR[cls]]=mirror_pose(p); G[MIRR[cls]]=list(g)
    return {'cfg':{'class_gains':G},'poses':[p.tolist() for p in P]}
def angdiff(a,b): return abs((a-b+180)%360-180)
def sector_items(cls,n):
    axes={'f':[0],'b':[180],'s':[90,270],'fl':[45,315],'bl':[135,225]}[cls]
    w={'f':25,'b':25,'s':25,'fl':20,'bl':20}[cls]
    it=[x for x in TRAIN if min(angdiff(x['ang'],a) for a in axes)<=w]
    return it[:n]
def cost_of(r,cls,ang):
    hand=r['t_floor']+r['t_self']
    c=20.0*(hand>0)+8.0*min(hand,2.0)
    c+=2.0*r['a_head']/30.0+1.0*r['a_torso']/15.0+1.5*r['f_torso']/4000.0+1.0*r['f_pelvis']/4000.0+0.5*r['f_arm']/4000.0
    c+=r['hand_v']/10.0+0.3*r['tau_sat_s']+r['ext_peak']/40.0
    ep=r['end_pose']
    want={'f':('prone',),'b':('supine',),'s':('supine','side_L','side_R'),'fl':('prone',),'bl':('supine',)}[cls]
    if ep not in want: c+=3.0
    return c
def fitness(args):
    v,cls,item=args
    p,g=pose_of(cls,v)
    spec=spec_with({cls:(p,g)},None)
    it=dict(item)
    gd=make_guard(spec)
    r=run_episode(cond_of(it),push=(it['J']/it['dur'],it['dur'],math.radians(it['ang'])),body=it.get('body',0),guard=gd,T_after=2.6)
    return cost_of(r,cls,it['ang']), (r['t_floor']+r['t_self'])==0
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('cls'); ap.add_argument('--gens',type=int,default=30); ap.add_argument('--pop',type=int,default=12)
    ap.add_argument('--items',type=int,default=24); ap.add_argument('--procs',type=int,default=5); ap.add_argument('--sigma',type=float,default=0.25); ap.add_argument('--seed',type=int,default=1)
    ap.add_argument('--init',default=None)
    a=ap.parse_args()
    cls=a.cls; sp=SPEC[cls]; lo=np.array([s[1] for s in sp]); hi=np.array([s[2] for s in sp]); x0=np.array([s[3] for s in sp])
    if a.init: x0=np.array(json.load(open(a.init))['x'])
    u0=(x0-lo)/(hi-lo)
    items=sector_items(cls,a.items); print(cls,'items',len(items),flush=True)
    es=cma.CMAEvolutionStrategy(np.clip(u0,0.02,0.98),a.sigma,{'bounds':[0,1],'popsize':a.pop,'seed':a.seed,'verbose':-9})
    best=(1e9,None); out=f'opt_{cls}.json'
    with Pool(a.procs) as pool:
        for gen in range(a.gens):
            t0=time.time(); X=es.ask(); jobs=[(lo+u*(hi-lo),cls,it) for u in X for it in items]
            R=pool.map(fitness,jobs); n=len(items)
            F=[float(np.mean([R[k*n+j][0] for j in range(n)])) for k in range(len(X))]
            H_=[sum(R[k*n+j][1] for j in range(n)) for k in range(len(X))]
            es.tell(X,F); k=int(np.argmin(F))
            if F[k]<best[0]: best=(F[k],(lo+X[k]*(hi-lo)).tolist())
            print(f'gen {gen} best {F[k]:.3f} hand_ok {H_[k]}/{n} mean {np.mean(F):.3f} overall {best[0]:.3f} ({time.time()-t0:.0f}s)',flush=True)
            json.dump({'x':best[1],'cost':best[0],'names':[s[0] for s in sp],'gen':gen},open(out,'w'))
