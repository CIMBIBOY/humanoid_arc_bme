import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import bk, arm, numpy as np
from player_core import load_traj
tr=load_traj('traj/getup_back_v2.npz'); cs,asym=bk.set_conditions('E0'); c,y=cs[0]
for nm,t2 in (('pit-2.6 r1.0',arm.override(arm.override(tr,0,-2.6,2.0,2.3,3.0,3.6),1,1.0,2.0,2.3,3.0,3.6)),('pit-2.0 r0.4',arm.override(arm.override(tr,0,-2.0,2.0,2.3,3.0,3.6),1,0.4,2.0,2.3,3.0,3.6))):
    r=bk.rollout(t2,c,y,asym,keep=True,hold=0.0,t_max=6.0); L=r['L']
    print(nm,'retries',r['retries'])
    print(' '.join('%.1f:%3.0f/%3.0f/%.2f'%(L['t'][i],L['tilt'][i],L['pitch'][i],L['z'][i]) for i in range(90,300,10)))
