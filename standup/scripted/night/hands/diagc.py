"""clearance diagnosis: per pair, time windows below the margin (plan time), over a set. python night/hands/diagc.py PLAN SET [N] [margin]"""
import sys, collections
sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import bk, numpy as np, clr
from player_core import load_traj
from multiprocessing import Pool
def run(a):
    tr,c,y,asym,mg=a
    cl=clr.Clr(mg)
    r=bk.rollout(tr,c,y,asym,keep=False,hold=1.0,probe=cl.probe)
    return cl.log, r
def windows(ts,gap=0.05):
    out=[]; s=p=ts[0]
    for t in ts[1:]:
        if t-p>gap: out.append((s,p)); s=t
        p=t
    out.append((s,p)); return out
if __name__=='__main__':
    tr=load_traj(sys.argv[1]); name=sys.argv[2]; N=int(sys.argv[3]) if len(sys.argv)>3 else 20; mg=float(sys.argv[4]) if len(sys.argv)>4 else 0.03
    cs,asym=bk.set_conditions(name)
    with Pool(10) as p: R=p.map(run,[(tr,c,y,asym,mg) for c,y in cs[:N]])
    print('stood',sum(r['stood'] for _,r in R),'/',len(R),'ok',sum(r['ok'] for _,r in R))
    pn=list(tr['phase_names']) if 'phase_names' in tr else []; ph=np.asarray(tr['phase'])
    def phase(t):
        i=min(int(t/tr['dt']),len(ph)-1); k=int(ph[i]); return str(pn[k]) if k<len(pn) else str(k)
    agg=collections.defaultdict(list)
    for log,r in R:
        tend=log[-1][0]-1.0
        byk=collections.defaultdict(list)
        for t,df,ds in log:
            if df<mg: byk['floor|'+'hand'].append((t,df))
            for k,v in ds.items():
                if v<mg: byk[k].append((t,v))
        for k,L in byk.items():
            ts=[t for t,_ in L]; vs=dict(L)
            for s,e in windows(ts):
                dm=min(v for t,v in L if s<=t<=e)
                agg[(k,phase(0.5*(s+e)))].append((s,e,dm))
    print('%-46s %-7s %4s %6s %6s %6s %6s'%('pair','phase','runs','t_min','t_max','dur','dmin'))
    for (k,phn),L in sorted(agg.items(),key=lambda kv:np.mean([a for a,_,_ in kv[1]])):
        print('%-46s %-7s %4d %6.2f %6.2f %6.2f %6.3f'%(k,phn,len(L),min(a for a,_,_ in L),max(b for _,b,_ in L),np.mean([b-a+0.02 for a,b,_ in L]),min(d for _,_,d in L)))
