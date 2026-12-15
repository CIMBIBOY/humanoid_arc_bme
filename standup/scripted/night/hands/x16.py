import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import ev, arm, comp, numpy as np, planedit as PE
from player_core import load_traj
def waist(tr,d,t0,t1,t2,t3):
    tr=dict(tr); q=np.asarray(tr['q_ref'],float).copy(); t=PE.tvec(tr); w=arm.win(t,t0,t1,t2,t3); q[:,14]=np.clip(q[:,14]+d*w,-0.5,0.5); tr['q_ref']=q; return tr
if __name__=='__main__':
    ev._P=ev.Pool(4)
    tr=load_traj('traj/getup_back_v2.npz')
    for d in (-0.2,0.15,0.3):
        ev.early(waist(tr,d,2.4,2.8,6.0,6.4),['E0','E3'],'waist %+.2f'%d,tmax=6.0)
    t2=arm.override(arm.override(tr,0,-2.0,2.0,2.3,3.0,3.6),1,0.4,2.0,2.3,3.0,3.6)
    for d in (0.15,0.3,0.45):
        ev.early(waist(t2,d,2.4,2.8,3.6,4.0),['E0'],'pit-2.0 r0.4 + waist %+.2f'%d,tmax=6.0)
