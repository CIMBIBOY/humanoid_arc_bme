import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import numpy as np, comp, arm, planedit as PE
from player_core import load_traj
import mujoco
tr=load_traj('traj/getup_back_v2.npz')
t2=tr
for k,v in ((0,0.3),(1,0.3),(3,1.3)): t2=arm.override(t2,k,v,3.0,3.3,8.8,9.4)
rows=np.arange(int(3.0/0.02),int(9.4/0.02))
t3,cs=comp.waist_compensate(tr,t2,rows)
i=int(5/0.02); print('waist corr at 5s',cs[i],'q waist',tr['q_ref'][i,12:15],'->',t3['q_ref'][i,12:15])
print('com shift before',comp.com_arm_shift(tr['q_ref'][i],t2['q_ref'][i]),'after',comp.com_arm_shift(tr['q_ref'][i],t3['q_ref'][i]))
print('range waist pitch',_s if False else '')
