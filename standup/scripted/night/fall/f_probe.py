import sys; sys.path.insert(0,'.')
from fg_opt import *
items=sector_items('f',8)
rng=np.random.default_rng(1)
base=[s[3] for s in SPEC['f']]
names=[s[0] for s in SPEC['f']]
cands=[]
for k in range(36):
    v=list(base)
    v[4]=rng.choice([-3.0,-2.6,-2.0,-1.0,0.0,0.5]); v[5]=rng.choice([0.0,0.4,0.8,1.2]); v[6]=rng.choice([-1.2,-0.6,0.0,0.6,1.2]); v[7]=rng.choice([-0.5,0.0,0.5,1.0,2.0])
    cands.append(v)
res=[]
for v in cands:
    p,g=pose_of('f',v); spec=spec_with({'f':(p,g)},None)
    ts=[];ss=[]
    for it in items:
        r=run_episode(cond_of(it),push=(it['J']/it['dur'],it['dur'],math.radians(it['ang'])),guard=make_guard(spec),T_after=2.6)
        ts.append(r['t_floor']); ss.append(r['t_self'])
    res.append((np.mean(ts)+np.mean(ss),np.mean(np.array(ts)==0)*0+sum(1 for a,b in zip(ts,ss) if a+b==0),v[4:8]))
res.sort(key=lambda x:x[0])
for r in res[:10]: print(np.round(r[0],2),r[1],np.round(r[2],2))
