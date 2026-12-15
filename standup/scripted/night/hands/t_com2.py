import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import numpy as np, comp
from player_core import load_traj
tr=load_traj('traj/getup_back_v2.npz'); q=np.asarray(tr['q_ref'])[int(3.0/0.02)].copy()
c0=comp.com_pel(q)
q2=q.copy(); q2[14]+=0.1; print('waist +0.1 ->',np.round(comp.com_pel(q2)-c0,4))
SG=np.array([1,-1,-1,1,-1,1,-1])
def pose(a): 
    q2=q.copy(); q2[15:22]=a; q2[22:29]=np.array(a)*SG; return q2
print('plan arm',np.round(q[15:22],2))
for a in ([-1.06,1.6,0,0.75,0,-0.29,0],[0,1.6,0,0,0,0,0],[-1.06,0.93,0,0.75,0,-0.29,0],[-0.5,1.3,0,0.4,0,0,0],[0.5,1.3,0,0.5,0,0,0],[-1.5,1.3,0,0.4,0,0,0],[-1.06,1.6,0,0.0,0,0,0],[-2.0,0.4,0,1.5,0,0,0]):
    print(np.round(a,2),'dcom',np.round(comp.com_pel(pose(a))-c0,4))
