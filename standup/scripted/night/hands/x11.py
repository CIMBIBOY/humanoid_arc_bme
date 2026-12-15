import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import ev, arm, comp, numpy as np
from player_core import load_traj
if __name__=='__main__':
    ev._P=ev.Pool(4)
    tr=load_traj('traj/getup_back_v2.npz')
    for roll,w in ((1.6,(2.0,2.2,3.0,3.6)),(1.3,(2.0,2.2,3.0,3.6)),(1.6,(2.0,2.2,4.5,5.5))):
        t2=arm.override(tr,1,roll,*w)
        rows=np.arange(int(1.9/0.02),int(w[3]/0.02)+20)
        for scale in (1.0,):
            t3,cs=comp.waist_compensate(tr,t2,rows,max_corr=0.5)
            t3['q_ref'][:,14]=np.clip(t3['q_ref'][:,14],-0.5,0.5)
            print('max waist corr',cs.max())
            ev.early(t3,['E0','E3'],'comp roll %.1f win %s'%(roll,w),tmax=6.0)
