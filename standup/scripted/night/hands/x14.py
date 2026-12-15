import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import ev, arm, comp, numpy as np
from player_core import load_traj
if __name__=='__main__':
    ev._P=ev.Pool(4)
    tr=load_traj('traj/getup_back_v2.npz')
    for pit,roll in ((-2.0,0.4),(-2.6,0.4),(-2.6,1.0),(-3.0,0.2)):
        for win in ((2.0,2.3,3.0,3.6),):
            t2=arm.override(tr,0,pit,*win); t2=arm.override(t2,1,roll,*win)
            ev.early(t2,['E0'],'nocomp pit %.1f roll %.1f'%(pit,roll),tmax=6.0)
            rows=np.arange(int(1.9/0.02),int(win[3]/0.02)+20)
            t3,cs=comp.waist_compensate(tr,t2,rows,max_corr=0.5); t3['q_ref'][:,14]=np.clip(t3['q_ref'][:,14],-0.5,0.5)
            print('  max waist corr %.2f'%np.abs(cs).max())
            ev.early(t3,['E0'],'comp   pit %.1f roll %.1f'%(pit,roll),tmax=6.0)
