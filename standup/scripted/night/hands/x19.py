import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import bk, numpy as np, collections, x17
from player_core import load_traj
tr=load_traj(sys.argv[1]); name=sys.argv[2]; tmax=float(sys.argv[3])
cs,asym=bk.set_conditions(name); res=[]
for i,(c,y) in enumerate(cs):
    x17.EV.clear(); r=bk.rollout(tr,c,y,asym,keep=False,hold=0.0,t_max=tmax)
    agg=collections.defaultdict(list)
    for t,k,p in x17.EV: agg[(k,p)].append(t)
    if agg: print(i,r['t_floor'],r['t_self'],[(k,p.replace('_link',''),round(min(ts),2),round(max(ts),2)) for (k,p),ts in agg.items()][:6])
