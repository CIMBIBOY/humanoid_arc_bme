import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[3] / 'standup/scripted')); sys.path.insert(0,'.')
import numpy as np, json
from multiprocessing import Pool
import hf_lib as H, player_core as PC
path=sys.argv[1]; seed=int(sys.argv[2]); n=int(sys.argv[3]); cal=sys.argv[4]=='cal'
tr=PC.load_traj(path)
def f(ci):
    r=H.run(tr,*ci,mon_scale=None); m=r.pop('mon'); r['t90_arm']=[float(v) for v in m.t90[15:29]]; r['heat']=[float(v) for v in m.heat[15:29]]; r['sp']=r.pop('self_pairs'); return r
if __name__=="__main__":
    cs=H.conditions(seed,n,cal=cal)
    with Pool(6) as p: R=p.map(f,cs)
    print(path.split('/')[-1],'seed',seed,'N',n,'cal' if cal else 'stock+0.6sh','stood',sum(r['ok'] for r in R),'gate',sum(r['gate_ok'] for r in R))
    print('t_floor max',max(r['t_floor'] for r in R),'median',np.median([r['t_floor'] for r in R]),'peakN',max(r['f_floor_peak'] for r in R),'t_self max',max(r['t_self'] for r in R),'t_clear max',max(r['t_clear'] for r in R),'min clr',min(r['min_clear'] for r in R))
    print('t90 arm any motor max',round(max(max(r['t90_arm']) for r in R),2),'t90 eff-scaled max',max(r['arm_t90c_max'] for r in R),'heat sh max',round(max(max(r['heat'][0],r['heat'][7]) for r in R),2),'wrist lim',max(r['wrist_lim_max'] for r in R),'vr',max(r['vr_max'] for r in R))
    st=[r for r in R if r['ok']]
    print('stood-only: t_floor max',max(r['t_floor'] for r in st),'t_self max',max(r['t_self'] for r in st),'heat sh max',round(max(max(r['heat'][0],r['heat'][7]) for r in st),2))
