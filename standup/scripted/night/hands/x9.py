import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import bk, ev, numpy as np
from player_core import load_traj
if __name__=='__main__':
    ev._P=ev.Pool(3)
    tr=load_traj('traj/getup_back_v2.npz')
    for n in ('E0','E3'):
        cs,asym=bk.set_conditions(n); asym=dict(asym or {}); asym['ghost_floor']=True
        R=ev._P.map(ev.job,[(tr,c,y,asym,9.3,{}) for c,y in cs]); print('ghost',n,ev.fmt(R),flush=True)
