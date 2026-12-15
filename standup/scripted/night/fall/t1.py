import sys; sys.path.insert(0,'.'); sys.path.insert(0,'..')
from fg_sim import *
import time
cs=H.conditions(101,40,cal=True)
c=make_cond(cs[0][0])
for ang in (0,90,180,270):
    for F in (60,120,200,300):
        t0=time.time()
        r=run_episode(c,push=(F,0.15,math.radians(ang)))
        print(ang,F,r['fell'],r['end_pose'],r['tilt_end'],r['z_end'],'t_floor',r['t_floor'],'t_self',r['t_self'],r['f_torso'],r['a_head'],round(time.time()-t0,1))
