import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import bk, numpy as np, arm, clr, hf_lib as H
from player_core import load_traj
from multiprocessing import Pool
def job(a):
    tr,c,y,asym=a
    cl=clr.Clr(0.03,margin_s=0.01,t_end=9.0,keep_log=False)
    r=bk.rollout(tr,c,y,asym,keep=False,hold=0.5,probe=cl.probe,t_max=9.3)
    r.update(cl.result()); return r
def evalset(tr,names,pool):
    for n in names:
        cs,asym=bk.set_conditions(n)
        R=pool.map(job,[(tr,c,y,asym) for c,y in cs])
        sit=sum(r['z_end']>0.1 and r['tilt_end']<60 for r in R)   # z at t_max 9.3 (seated)
        print(n,'sit-up ok',sum(r['tilt_end']<40 for r in R),'/20 tf mean %.2f max %.2f ts mean %.2f hf %.4f hs %.4f dminf %.3f'%(np.mean([r['t_floor'] for r in R]),max(r['t_floor'] for r in R),np.mean([r['t_self'] for r in R]),np.mean([r['hf'] for r in R]),np.mean([r['hs'] for r in R]),min(r['dmin_f'] for r in R)),flush=True)
if __name__=='__main__':
    tr=load_traj('traj/getup_back_v2.npz')
    pool=Pool(10)
    print('base'); evalset(tr,['E0','E1','E2','E3','F0'],pool)
    for el in (1.2,1.6,2.0):
        print('elbow',el); evalset(arm.override(tr,3,el,1.9,2.1,3.6,3.9),['E0','E1','E2','E3','F0'],pool)
