import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import bk, numpy as np, clr
from player_core import load_traj
tr=load_traj(sys.argv[1]); name,i=sys.argv[2].split(':'); cs,asym=bk.set_conditions(name); c,y=cs[int(i)]
cl=clr.Clr(0.03,margin_s=0.01,keep_log=True)
r=bk.rollout(tr,c,y,asym,keep=True,hold=0.0,probe=cl.probe,t_max=1.6)
L=r['L']
print('plan row0-3 arm R',np.round(tr['q_ref'][[0,5,10,20],22:29],2))
for k in range(0,16):
    t,df,ds=cl.log[k]; key='right_wrist_yaw|right_hip_roll'
    print('t %.2f d(wyaw|hiproll) %.4f  q armR %s cmd %s'%(t,ds.get(key,9),np.round(L['q'][k][22:26],2),''))
