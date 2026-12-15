import sys; sys.path.insert(0,'.'); sys.path.insert(0,'..')
from fg_sim import *
from balance import Balancer, quat_to_rot
tr=load_traj(PLAN)
class Probe:
    state='probe'
    def __init__(s):
        s.b=Balancer(com_pelvis=tr['com_b'][-1],e_ref=tr['e_ref'][-1]); s.rows=[]; s.prev=None
    def step(s,t,q,dq,quat,gyro,q_cmd=None):
        e=s.b.error(q,quat)-tr['e_ref'][-1]
        R=quat_to_rot(quat); tilt=np.degrees(np.arccos(R[2,2]))
        s.rows.append((t,e[0],e[1],tilt,*gyro))
        return None
cs=H.conditions(101,40,cal=True)
c=make_cond(cs[0][0])
import sys
for ang in (0,180,90,270):
  for F in (40,60,80,120):
    p=Probe(); r=run_episode(c,push=(F,0.15,math.radians(ang)),guard=p,T_after=3.0)
    A=np.array(p.rows)
    i0=int(1.0/0.02)
    print('ang',ang,'F',F,'fell',r['fell'],'end',r['end_pose'])
    for k in range(i0,i0+40,3):
        t,ex,ey,tl,gx,gy,gz=A[k]
        print('  t%.2f e=(%.3f,%.3f) tilt %.1f gyro (%.2f %.2f)'%(t-1.0,ex,ey,tl,gx,gy))
