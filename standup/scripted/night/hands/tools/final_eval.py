import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands'))
import bk, numpy as np, hf_lib as H
from player_core import load_traj
tr=load_traj(sys.argv[1]); NP=int(sys.argv[2])
bk.SETS['U0']=dict(seed=303,asym=None); bk.SETS['U1']=dict(seed=303,asym=dict(dy=0.02,kpL=0.95)); bk.SETS['U2']=dict(seed=404,asym=dict(dy=-0.015,kpR=0.9,friction=0.6))
for n in sys.argv[3].split(','):
    cs,asym=bk.set_conditions(n); R=bk.run_set(tr,cs,asym,procs=NP,hold=3.0)
    st=sum(r['stood'] for r in R); fl=sum(r['fall'] for r in R); ok=sum(r['ok'] for r in R)
    print('%s stood %d/20 falls %d ok %d  t_floor mean %.2f max %.2f  t_self mean %.2f max %.2f  retries %d  tilt_end max %.1f  hipTau max %.0f z_end min %.2f'%(n,st,fl,ok,np.mean([r['t_floor'] for r in R]),max(r['t_floor'] for r in R),np.mean([r['t_self'] for r in R]),max(r['t_self'] for r in R),sum(r['retries'] for r in R),max(r['tilt_end'] for r in R),max(r['hip_tau_max'] for r in R),min(r['z_end'] for r in R)),flush=True)
