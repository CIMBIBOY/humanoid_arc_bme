import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import ev, bk, numpy as np
from player_core import load_traj
CURL=lambda a,b,c: [0,0,a,-b,-c,-b,-c, 0,0,-a,b,c,b,c]
if __name__=='__main__':
    tr=load_traj('traj/getup_back_v2.npz')
    for nm,h in (('open',None),('half',CURL(0.8,0.8,1.0)),('fist',CURL(1.5,1.5,1.8))):
        for n in ('E0','E3'):
            cs,asym=bk.set_conditions(n); asym=dict(asym or {}); 
            if h is not None: asym['hand']=h
            R=ev.pool().map(ev.job,[(tr,c,y,asym,9.3,{}) for c,y in cs])
            print(nm,n,ev.fmt(R),flush=True)
