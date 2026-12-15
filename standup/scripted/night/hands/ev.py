import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import bk, numpy as np, clr
from multiprocessing import Pool
_P=None
def pool(n=10):
    global _P
    if _P is None: _P=Pool(n)
    return _P
def job(a):
    tr,c,y,asym,tmax,kw=a
    cl=clr.Clr(0.03,margin_s=0.01,t_end=9.0 if tmax else None,keep_log=False)
    r=bk.rollout(tr,c,y,asym,keep=False,hold=0.5 if tmax else 3.0,probe=cl.probe,t_max=tmax,**kw)
    r.update(cl.result()); return r
def early(tr,names,tag='',tmax=9.3,verbose=True):
    """sit-up phase only (to 9.3 s): stood-at-9.3 proxy = tilt_end<40; contact + clearance hinge"""
    out={}
    for n in names:
        cs,asym=bk.set_conditions(n)
        R=pool().map(job,[(tr,c,y,asym,tmax,{}) for c,y in cs])
        out[n]=R
        if verbose: print(tag,n,fmt(R),flush=True)
    return out
def fmt(R):
    return 'sit %d/20 tf mean %.2f max %.2f ts mean %.3f max %.2f | hf %.4f hs %.4f dminf %.3f'%(sum(r['tilt_end']<40 for r in R),np.mean([r['t_floor'] for r in R]),max(r['t_floor'] for r in R),np.mean([r['t_self'] for r in R]),max(r['t_self'] for r in R),np.mean([r['hf'] for r in R]),np.mean([r['hs'] for r in R]),min(r['dmin_f'] for r in R))
def full(tr,names,tag=''):
    out={}
    for n in names:
        cs,asym=bk.set_conditions(n)
        R=pool().map(job,[(tr,c,y,asym,None,{}) for c,y in cs])
        out[n]=R
        print(tag,n,'stood %d ok %d falls %d tf %.2f/%.2f ts %.3f/%.2f hf %.4f hs %.4f'%(sum(r['stood'] for r in R),sum(r['ok'] for r in R),sum(r['fall'] for r in R),np.mean([r['t_floor'] for r in R]),max(r['t_floor'] for r in R),np.mean([r['t_self'] for r in R]),max(r['t_self'] for r in R),np.mean([r['hf'] for r in R]),np.mean([r['hs'] for r in R])),flush=True)
    return out
