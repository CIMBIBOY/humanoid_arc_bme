import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands')); 
import bk, numpy as np, hf_lib as H, planedit as PE
from player_core import load_traj
from multiprocessing import Pool
new=load_traj('traj/getup_back_v1.npz'); old=PE.base()
for name,tr in (('candA9',old),('back_v1',new)):
    for n in ('E0','D4'):
        cs,asym=bk.set_conditions(n); R=bk.run_set(tr,cs,asym,procs=7,hold=3.0)
        ok=[r for r in R if r['stood']]
        print(name,n,'stood',len(ok),'roll_amp_end med %.2f max %.2f deg | gyro_rms_end med %.3f max %.3f'%(np.median([r['roll_amp_end'] for r in ok]),max(r['roll_amp_end'] for r in ok),np.median([r['gyro_rms_end'] for r in ok]),max(r['gyro_rms_end'] for r in ok)),flush=True)
