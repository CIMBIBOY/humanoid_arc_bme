import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import ev, arm, numpy as np
from player_core import load_traj
if __name__=='__main__':
    tr=load_traj('traj/getup_back_v2.npz')
    for roll in (1.4,1.6,1.9):
        for pit in (None,-0.4,0.3):
            t2=arm.override(tr,1,roll,2.0,2.2,3.5,3.8)
            if pit is not None: t2=arm.override(t2,0,pit,2.0,2.2,3.5,3.8)
            ev.early(t2,['E0','E3'],'roll %.1f pit %s'%(roll,pit))
