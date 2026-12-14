import sys; sys.path.insert(0,'.'); sys.path.insert(0,'../..')
from fg_sim import *
from fall_guard import FallGuard
tr=load_traj(PLAN)
cs=H.conditions(101,40,cal=True)
c=make_cond(cs[0][0])
for ang in (0,180,90,270,45,225):
    for F in (50,150):
        g=FallGuard(com_b=tr['com_b'][-1]); g.e_nom=np.array([0.0,0.0])
        r0=run_episode(c,push=(F,0.15,math.radians(ang)))
        g=FallGuard(com_b=tr['com_b'][-1])
        r=run_episode(c,push=(F,0.15,math.radians(ang)),guard=g)
        print(ang,F,'| base',r0['end_pose'],r0['t_floor'],r0['t_self'],r0['f_torso'],r0['a_head'],'| guard fire',r['t_fire'],g.reason,None if g.direction is None else round(g.direction),r['end_pose'],'floor',r['t_floor'],'self',r['t_self'],'ft',r['f_torso'],'fp',r['f_pelvis'],'ah',r['a_head'],'tau',r['tau_over'],r['state'] if 'state' in r else g.state)
