import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import ev, arm, numpy as np
from player_core import load_traj
if __name__=='__main__':
    ev._P=ev.Pool(4)
    tr=load_traj('traj/getup_back_v2.npz')
    print('base'); ev.early(tr,['E0'],'base',tmax=4.5)
    for d in (-0.15,-0.3,-0.5):
        for (t0,t1,t2,t3) in ((2.0,2.2,2.9,3.2),(1.9,2.1,3.3,3.6)):
            t2_=arm.offset(tr,0,d,t0,t1,t2,t3); ev.early(t2_,['E0','E3'],'dpitch %.2f win %s'%(d,(t0,t3)),tmax=4.5)
