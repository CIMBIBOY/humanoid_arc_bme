import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import ev, arm, numpy as np
from player_core import load_traj
if __name__=='__main__':
    ev._P=ev.Pool(4)
    tr=load_traj('traj/getup_back_v2.npz')
    for roll in (1.3,1.6):
        for w in ((2.0,2.2,2.8,3.0),(2.0,2.2,3.0,3.6),(2.0,2.2,4.5,5.5),(2.4,2.6,3.0,3.4)):
            ev.early(arm.override(tr,1,roll,*w),['E0'],'roll %.1f win %s'%(roll,w),tmax=6.0)
