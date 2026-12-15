import sys; sys.path.insert(0,'.')
from fg_eval import *
import os
S=json.load(open('sets_pelvis.json'))
for cfg in ({}, {'alert_roll':0.7}, {'alert_roll':0.7,'alert_rate':0.15,'alert_sd':-0.07}):
    R=[]
    for it in S['D0'][:20]:
        g=make_guard({'cfg':cfg}); r=run_episode(cond_of(it),push=(it['J']/it['dur'],it['dur'],math.radians(it['ang'])),body=1,guard=g,T_after=2.5)
        fh=getattr(r['rig'],'first_hand',None)
        R.append((r['hand_ok'],r['t_self'],r['t_floor'],None if fh is None else round(fh[0]-1,2)))
    print(cfg,'hand_ok',sum(x[0] for x in R),'/20 selfT',round(np.mean([x[1] for x in R]),2),'floorT',round(np.mean([x[2] for x in R]),2),flush=True)
