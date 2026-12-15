import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import ev, arm, comp, numpy as np, planedit as PE, x16, itertools
from player_core import load_traj
if __name__=='__main__':
    ev._P=ev.Pool(4)
    tr=load_traj('traj/getup_back_v2.npz')
    for pit,roll,el in itertools.product((-1.6,-2.0,-2.4),(0.6,0.9,1.2),(None,1.2)):
        t2=arm.override(tr,0,pit,2.0,2.3,3.0,3.6); t2=arm.override(t2,1,roll,2.0,2.3,3.0,3.6)
        if el is not None: t2=arm.override(t2,3,el,2.0,2.3,3.0,3.6)
        t2=x16.waist(t2,0.3,2.4,2.8,3.6,4.0)
        ev.early(t2,['E0','E3'],'pit %.1f roll %.1f el %s'%(pit,roll,el),tmax=6.0)
