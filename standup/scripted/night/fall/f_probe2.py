import sys; sys.path.insert(0,'.')
from fg_opt import *
import itertools
items=sector_items('f',6)
base=[s[3] for s in SPEC['f']]
res=[]
for sp,sr,sy,el in itertools.product((-3.0,-2.6),(0.0,0.5,1.0),(0.0,),(-0.5,0.0,0.5)):
    v=list(base); v[4:8]=[sp,sr,sy,el]
    p,g=pose_of('f',v); spec=spec_with({'f':(p,g)},None)
    ts=[]
    for it in items:
        r=run_episode(cond_of(it),push=(it['J']/it['dur'],it['dur'],math.radians(it['ang'])),guard=make_guard(spec),T_after=2.6)
        ts.append(r['t_floor']+r['t_self'])
    res.append((float(np.mean(ts)),sum(t==0 for t in ts),(sp,sr,sy,el)))
    print(res[-1],flush=True)
