import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import bk, numpy as np
from player_core import load_traj
tr=load_traj(sys.argv[1]); name=sys.argv[2]
cs,asym=bk.set_conditions(name)
for i in [int(a) for a in sys.argv[3].split(',')]:
    c,y=cs[i]; r=bk.rollout(tr,c,y,asym,keep=True,hold=1.0); L=r['L']
    tl=np.asarray(L['tilt']); t=np.asarray(L['t'])
    # first time tilt>45 after 3.0
    bad=np.nonzero((tl>45)&(t>3.0))[0]
    print(name,i,'stood',r['stood'],'retries',r['retries'],'abort',r['abort'],'z_end %.2f'%r['z_end'],'first bad t',round(float(t[bad[0]]),2) if len(bad) else None,'dmass',round(c['rand'].get('dmass',0),2))
