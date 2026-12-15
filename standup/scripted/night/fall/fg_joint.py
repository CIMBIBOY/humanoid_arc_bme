"""Joint CMA-ES of two neighbouring classes (e.g. f + fl) in the context of the embedded poses. usage: python fg_joint.py f fl --gens 14"""
import sys, json, argparse, time
from fg_opt import *
from multiprocessing import Pool
def fit(args):
    v,classes,(lab,item)=args
    sel={}; k=0
    for c in classes:
        n=len(SPEC[c]); sel[c]=pose_of(c,v[k:k+n]); k+=n
    spec=spec_with(sel,None)
    gd=make_guard(spec)
    r=run_episode(cond_of(item),push=(item['J']/item['dur'],item['dur'],math.radians(item['ang'])),body=item.get('body',0),guard=gd,T_after=2.6)
    return cost_of(r,lab,item['ang']),(r['t_floor']+r['t_self'])==0
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('classes',nargs='+'); ap.add_argument('--gens',type=int,default=14); ap.add_argument('--pop',type=int,default=14)
    ap.add_argument('--items',type=int,default=20); ap.add_argument('--procs',type=int,default=5); ap.add_argument('--sigma',type=float,default=0.1); ap.add_argument('--seed',type=int,default=1)
    ap.add_argument('--init',nargs='+',required=True); ap.add_argument('--ctx',nargs='*',default=[]); ap.add_argument('--ctx_items',type=int,default=8); ap.add_argument('--out',default='joint.json')
    a=ap.parse_args(); cl=a.classes
    lo=np.concatenate([[s[1] for s in SPEC[c]] for c in cl]); hi=np.concatenate([[s[2] for s in SPEC[c]] for c in cl])
    x0=np.concatenate([json.load(open(f))['x'] for f in a.init]); u0=(x0-lo)/(hi-lo)
    items=[]
    for c in cl: items+=[(c,i) for i in sector_items(c,a.items)]
    for c in a.ctx: items+=[(c,i) for i in sector_items(c,a.ctx_items)]
    print(cl,'items',len(items),flush=True)
    es=cma.CMAEvolutionStrategy(np.clip(u0,0.02,0.98),a.sigma,{'bounds':[0,1],'popsize':a.pop,'seed':a.seed,'verbose':-9})
    best=(1e9,None)
    with Pool(a.procs) as pool:
        for gen in range(a.gens):
            t0=time.time(); X=es.ask(); jobs=[(lo+u*(hi-lo),cl,it) for u in X for it in items]
            R=pool.map(fit,jobs); n=len(items)
            F=[float(np.mean([R[k*n+j][0] for j in range(n)])) for k in range(len(X))]
            H_=[sum(R[k*n+j][1] for j in range(n)) for k in range(len(X))]
            es.tell(X,F); k=int(np.argmin(F))
            if F[k]<best[0]: best=(F[k],(lo+X[k]*(hi-lo)).tolist())
            print(f'gen {gen} best {F[k]:.3f} hand_ok {H_[k]}/{n} mean {np.mean(F):.3f} overall {best[0]:.3f} ({time.time()-t0:.0f}s)',flush=True)
            json.dump({'x':best[1],'cost':best[0],'classes':cl,'gen':gen},open(a.out,'w'))
