import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[3] / 'standup/scripted')); sys.path.insert(0,'.')
import numpy as np, json
from multiprocessing import Pool
import try3, hf_lib as H, hf_plan as HP
def f(args):
    kw,ci=args
    tr=HP.plan(try3.keys(**kw)); r=H.run(tr,*ci); m=r.pop('mon'); r['sp']=r.pop('self_pairs'); return r
if __name__=="__main__":
    kw=json.loads(sys.argv[1]); n=int(sys.argv[2]); seed=int(sys.argv[3]) if len(sys.argv)>3 else 7
    cs=H.conditions(seed,n,cal=True)
    with Pool(6) as p: R=p.map(f,[(kw,c) for c in cs])
    print('ok',sum(r['ok'] for r in R),'gate',sum(r['gate_ok'] for r in R),'pass',sum(r['pass'] for r in R),'/',n)
    for k in ('t_floor','t_self','t_clear','arm_t90c_max','wrist_lim_max','vr_max','heat_sh_max'): print(k,max(r[k] for r in R),end=' | ')
    print('min_clear',min(r['min_clear'] for r in R))
    from collections import Counter
    c=Counter(); [c.update(r['sp']) for r in R]; print(c.most_common(6))
    print([ (r['ok'],r['zs'],(r['abort'] or '')[:25]) for r in R])
