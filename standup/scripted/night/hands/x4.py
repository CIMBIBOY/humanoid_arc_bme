import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import bk, arm, numpy as np
from player_core import load_traj
tr=load_traj('traj/getup_back_v2.npz'); cs,asym=bk.set_conditions('E0'); c,y=cs[0]
for nm,t2 in (('base',tr),('roll1.6',arm.override(tr,1,1.6,2.0,2.2,3.5,3.8))):
    r=bk.rollout(t2,c,y,asym,keep=True,hold=0.0,t_max=9.5); L=r['L']
    print(nm,'retries',r['retries'])
    for i in range(80,480,20): print(' t %.1f tilt %3.0f z %.2f pitch %4.0f'%(L['t'][i],L['tilt'][i],L['z'][i],L['pitch'][i]),end=';')
    print()
