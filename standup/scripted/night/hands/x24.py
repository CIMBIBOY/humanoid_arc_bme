import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import bk, numpy as np, collections, x17
from player_core import load_traj
tr=load_traj(sys.argv[1])
for spec in sys.argv[2:]:
    name,i=spec.split(':'); i=int(i); cs,asym=bk.set_conditions(name); c,y=cs[i]
    x17.EV.clear(); r=bk.rollout(tr,c,y,asym,keep=False,hold=1.0)
    agg=collections.defaultdict(list)
    for t,k,p in x17.EV: agg[(k,p)].append(t)
    print(spec,'stood',r['stood'],'fall',r['fall'],'retries',r['retries'],'tf %.2f ts %.2f'%(r['t_floor'],r['t_self']),'dmass %.2f'%c['rand'].get('dmass',0),[(k,p.replace('_link',''),round(min(ts),2),round(max(ts),2)) for (k,p),ts in agg.items()][:5])
