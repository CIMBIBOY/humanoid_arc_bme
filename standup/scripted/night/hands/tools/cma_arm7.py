import sys,json,time; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands')); 
import numpy as np, cma, bk, planedit as PE, hf_lib as H, export
from multiprocessing import Pool
NP=int(sys.argv[1]); OUT=sys.argv[2]; GENS=int(sys.argv[3]); SITJ=sys.argv[4]
cs=H.conditions(31,16,cal=True)
_rr=np.random.default_rng(9)
AS=[None,bk.SETS['E1']['asym'],bk.SETS['E2']['asym'],bk.SETS['E3']['asym']]
for k in (3,6,9,12): cs[k][0]['rand']['dmass']=float(_rr.uniform(4.0,4.6))
cs=[(c,y,AS[k%4]) for k,(c,y) in enumerate(cs)]
BASE=export.build(SITJ,None,ankle=0.2)
ANCH=(0.8,1.2,1.6,2.0,2.4,2.8,3.5,4.5,5.6,6.5,8.0)
PE.ARM3=ANCH
NA=len(ANCH)-1; LO=np.tile([-1.0,-0.4,-1.0],NA); HI=np.tile([0.8,1.0,0.8],NA)
LO[:9]=0.0; HI[:9]=1e-6; LO[9:12]=[-0.4,-0.2,-0.4]; HI[9:12]=[0.4,0.4,0.4]
def one(a):
    x,c,y,asy=a
    tr=PE.arm_edit2(BASE,x,anchors=ANCH)
    r=bk.rollout(tr,c,y,asy,keep=True,t_max=12.5,hold=0.0)
    L=r['L']; late=np.asarray(L['tilt'])[np.asarray(L['t'])>3.5]; return (1.0 if (late.max()<45 and L['z'][-1]>0.33 and abs(L['pitch'][-1])<45) else 0.0),r['t_floor'],r['t_self'],0
def evalx(pool,x,detail=False):
    R=pool.map(one,[(x,c,y,a) for c,y,a in cs])
    J=np.mean([ (0 if z>0.5 else 6)+3*min(1,tf)+3*min(1,ts) for z,tf,ts,_ in R])
    J+=0.3*np.mean([tf+ts for z,tf,ts,_ in R])+0.03*np.sum(np.abs(np.asarray(x)))+0.03*np.sum(np.abs(np.diff(np.asarray(x).reshape(-1,3),axis=0)))
    if detail: return J,dict(sit=sum(r[0]>0.5 for r in R),tfl=[round(r[1],1) for r in R],tse=[round(r[2],2) for r in R])
    return J
if __name__=='__main__':
    pool=Pool(NP)
    x0=np.zeros(3*NA)
    pass
    J0,d0=evalx(pool,x0,True); print('base',J0,d0,flush=True)
    es=cma.CMAEvolutionStrategy((x0-LO)/(HI-LO),0.15,dict(popsize=14,bounds=[0,1],seed=5,verbose=-9))
    best=(J0,x0)
    for g in range(GENS):
        X=es.ask(); F=[evalx(pool,LO+np.array(x)*(HI-LO)) for x in X]
        es.tell(X,F); i=int(np.argmin(F))
        if F[i]<best[0]: best=(F[i],LO+np.array(X[i])*(HI-LO))
        print(g,round(min(F),2),round(best[0],2),flush=True)
        json.dump(dict(J=best[0],x=best[1].tolist()),open(OUT,'w'))
    J,d=evalx(pool,best[1],True); print('best',J,d,np.round(best[1],2))
