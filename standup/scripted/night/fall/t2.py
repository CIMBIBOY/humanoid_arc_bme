import sys; sys.path.insert(0,'.'); sys.path.insert(0,'..')
from fg_sim import *
cs=H.conditions(101,40,cal=True)
c=make_cond(cs[0][0])
for ang in (0,180,90):
    r=run_episode(c,push=(150,0.15,math.radians(ang)))
    print(ang,r['f_peak'] if 'f_peak' in r else '', {k:round(v) for k,v in r['rig'].contact_log.items()}, r['t_first'], r['first_body'], r['v_imp'], r['hand_v'], r['tau_over'], r['ext_peak'], r['ext_which'])
