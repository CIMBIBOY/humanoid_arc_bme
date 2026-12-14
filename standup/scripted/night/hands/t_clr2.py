import sys; sys.path.insert(0,'night/hands')
import bk, numpy as np, clr
from player_core import load_traj
tr=load_traj(sys.argv[1])
cs,asym=bk.set_conditions('E0'); c,y=cs[0]
cl=clr.Clr(0.03)
r=bk.rollout(tr,c,y,asym,keep=False,hold=3.0,probe=cl.probe)
neg=[(round(t,2),k,round(v,4)) for t,df,ds in cl.log for k,v in ds.items() if v<=0.001]
print(len(neg),neg[:20])
print('floor neg',[(round(t,2),round(df,3)) for t,df,ds in cl.log if df<0][:20])
