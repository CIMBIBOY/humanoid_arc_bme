import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import bk, ev, arm, comp, seatfb, numpy as np
from player_core import load_traj
from multiprocessing import Pool
def jobp(a):
    tr,c,y,asym,tmax,cfg=a
    cls=seatfb.make_cls(cfg[0],**cfg[1]) if cfg else None
    import clr
    cl=clr.Clr(0.03,margin_s=0.01,t_end=6.1,keep_log=False,t_lo=1.8)
    r=bk.rollout(tr,c,y,asym,keep=True,hold=0.0,probe=cl.probe,t_max=tmax,player_cls=cls)
    r.update(cl.result()); return r
def pitchref(tr,pool):
    cs,asym=bk.set_conditions('E0')
    R=pool.map(jobp,[(tr,c,y,asym,9.4,None) for c,y in cs])
    P=np.array([r['L']['pitch'][:470] for r in R]); return np.median(P,axis=0)
if __name__=='__main__':
    pool=Pool(4); tr=load_traj('traj/getup_back_v2.npz')
    pr=np.load('night/hands/data/pitch_ref_v2.npy')
    for roll,w in ((1.3,(2.0,2.2,3.0,3.6)),(1.6,(2.0,2.2,3.0,3.6))):
        t2=arm.override(tr,1,roll,*w)
        for k in (0.01,0.02,0.04):
            cls=(pr,dict(k=k)) if k>0 else None
            for n in ('E0','E3'):
                cs,asym=bk.set_conditions(n)
                R=pool.map(jobp,[(t2,c,y,asym,6.0,cls) for c,y in cs])
                print('roll',roll,'k',k,n,ev.fmt(R),flush=True)
