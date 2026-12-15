import sys; sys.path.insert(0,'night/hands')
import bk, numpy as np, time, clr
from player_core import load_traj
tr=load_traj(sys.argv[1])
cs,asym=bk.set_conditions('E0')
c,y=cs[0]
cl=clr.Clr(0.03)
t0=time.time()
r=bk.rollout(tr,c,y,asym,keep=False,hold=3.0,probe=cl.probe)
print('time',time.time()-t0,'stood',r['stood'],'tf',r['t_floor'],'ts',r['t_self'])
print({k:v for k,v in cl.result().items() if k!='pair_dmin'})
print(sorted(cl.result()['pair_dmin'].items(),key=lambda kv:kv[1])[:12])
# final stance distances
tt,df,ds=cl.log[-1]; print('end',df,sorted(ds.items(),key=lambda kv:kv[1])[:8])
