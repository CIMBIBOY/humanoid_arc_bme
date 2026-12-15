import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands'))
import bk, numpy as np
from player_core import load_traj
tr=load_traj(sys.argv[1]); NPR=int(sys.argv[2])
for n in sys.argv[3].split(','):
    cs,asym=bk.set_conditions(n); R=bk.run_set(tr,cs,asym,procs=NPR,hold=3.0)
    bad=[(i,round(r['z_end'],2)) for i,r in enumerate(R) if not r['stood']]
    print('%s stood %d/20 ok %d  t_floor mean %.2f max %.2f  t_self mean %.2f max %.2f  bad %s'%(n,sum(r['stood'] for r in R),sum(r['ok'] for r in R),np.mean([r['t_floor'] for r in R]),max(r['t_floor'] for r in R),np.mean([r['t_self'] for r in R]),max(r['t_self'] for r in R),bad),flush=True)
