import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands'))
import bk, numpy as np
from player_core import load_traj
tr=load_traj('traj/getup_back_v1.npz'); cs,asym=bk.set_conditions('E0')
for mg in (0.0,0.03):
    r=bk.rollout(tr,*cs[0],asym,keep=False,margin=mg); print('margin',mg,r['stood'],r['t_floor'],r['t_self'],r['self_pairs'],'z_end',r['z_end'],'hipTau',r['hip_tau_max'])
