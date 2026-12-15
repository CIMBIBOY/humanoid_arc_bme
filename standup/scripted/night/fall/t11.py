import sys; sys.path.insert(0,'.')
from fg_eval import *
import os
S=json.load(open(os.environ['FG_SETS']))
res={}
for nm in ('D0','D2'):
    R=[]
    for it in S[nm][:int(sys.argv[1])]:
        g=make_guard({'cfg':{}}); r=run_episode(cond_of(it),push=(it['J']/it['dur'],it['dur'],math.radians(it['ang'])),body=it.get('body',0),guard=g,T_after=2.0)
        R.append((r['t_fire'],g.reason,r['t_self'],r['t_floor']))
    print(nm,'fired',sum(x[0] is not None for x in R),'/',len(R),'t_fire med',np.median([x[0] for x in R if x[0] is not None]) if any(x[0] is not None for x in R) else None,'reasons',{k:sum(1 for x in R if x[1]==k) for k in set(x[1] for x in R)})
