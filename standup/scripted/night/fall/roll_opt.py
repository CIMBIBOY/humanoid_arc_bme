import sys, time; sys.path.insert(0,'.')
from roll_t4 import *
import cma
from fall_guard import _arm, mirror_arm, build_pose
from multiprocessing import Pool
SP=[('wy1',0.8,2.4,1.5),('t1',0.6,2.0,1.2),('t2',0.8,2.5,1.5),('hip',-0.5,0.5,0.0),('knee',0.0,1.0,0.2),
    ('Lsp',-3.0,0.5,-1.5),('Lsr',0.0,2.0,0.3),('Lsy',-1.5,1.5,0.0),('Lel',0.0,2.0,1.4),
    ('Rsp',-3.0,0.5,-1.5),('Rsr',0.0,2.0,0.3),('Rsy',-1.5,1.5,0.0),('Rel',0.0,2.0,1.4)]
def stages_of(v):
    d=dict(zip([s[0] for s in SP],v))
    leg=np.array([d['hip'],0,0,d['knee'],0.0,0]); L=_arm(d['Lsp'],d['Lsr'],d['Lsy'],d['Lel']); R=mirror_arm(_arm(d['Rsp'],d['Rsr'],d['Rsy'],d['Rel']))
    p1=build_pose(leg,leg.copy(),np.array([d['wy1'],0,0]),L,R); p2=p1.copy(); p2[12]=0.0
    return [[d['t1'],p1.tolist()],[d['t2'],p2.tolist()]]
def cost(args):
    v,k,i=args
    r,g=run2(SETS[k][i],stages_of(v),T=6.0)
    hand=r['t_floor']+r['t_self']
    c=(0 if g.pose=='supine' else 10.0)+20.0*(hand>0)+8.0*min(hand,2.0)+r['hand_v']/10.0
    return c,(g.pose=='supine' and hand==0)
if __name__=='__main__':
    procs=int(sys.argv[1]); gens=int(sys.argv[2])
    items=[(k,i) for k,i in sides if k=='D0']
    lo=np.array([s[1] for s in SP]); hi=np.array([s[2] for s in SP]); x0=np.array([s[3] for s in SP])
    es=cma.CMAEvolutionStrategy((x0-lo)/(hi-lo),0.25,{'bounds':[0,1],'popsize':10,'seed':3,'verbose':-9})
    best=(1e9,None)
    with Pool(procs) as pool:
        for gen in range(gens):
            t0=time.time(); X=es.ask(); jobs=[(lo+u*(hi-lo),k,i) for u in X for k,i in items]
            R=pool.map(cost,jobs); n=len(items)
            F=[float(np.mean([R[a*n+j][0] for j in range(n)])) for a in range(len(X))]; OK=[sum(R[a*n+j][1] for j in range(n)) for a in range(len(X))]
            es.tell(X,F); a=int(np.argmin(F))
            if F[a]<best[0]: best=(F[a],(lo+X[a]*(hi-lo)).tolist())
            print(f'gen {gen} best {F[a]:.2f} ok {OK[a]}/{n} overall {best[0]:.2f} ({time.time()-t0:.0f}s)',flush=True)
            json.dump({'x':best[1],'names':[s[0] for s in SP],'cost':best[0]},open('roll_best.json','w'))
