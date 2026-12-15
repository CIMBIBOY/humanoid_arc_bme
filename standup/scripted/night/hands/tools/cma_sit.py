import sys,json,time; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands')); 
import numpy as np, cma, bk, planedit as PE, hf_lib as H, h6
from multiprocessing import Pool
USE_HOVER=int(sys.argv[1]); NP=int(sys.argv[2]); OUT=sys.argv[3]; GENS=int(sys.argv[4])
base_p=np.array([1.37,0.22,-1.30,0.0,1.6,0.4,0.0,0.0,0.0,0.0,1.0])
LO=np.array([1.30,0.15,-1.7,0.0,1.3,0.2,0.0,-0.15,-0.5,-0.5,1.0]); HI=np.array([1.55,0.45,-0.9,1.2,1.9,0.7,0.6,0.15,0.3,0.5,1.5])
hb=np.array([1.75,2.4,0.1,0.4]); hlo=np.array([1.6,2.1,-0.1,0.2]); hhi=np.array([1.9,2.8,0.4,0.8])
if USE_HOVER: base_p=np.r_[base_p,hb]; LO=np.r_[LO,hlo]; HI=np.r_[HI,hhi]
import os
if os.environ.get('INIT'): base_p=np.clip(np.array(json.load(open(os.environ['INIT']))['x']),LO,HI)
cs=H.conditions(7,20,cal=True)+H.conditions(11,10,cal=True)
_hv=H.conditions(21,10,cal=True); _rr=np.random.default_rng(5)
for c,y in _hv: c['rand']['dmass']=float(_rr.uniform(4.0,4.6))
cs=cs+_hv
def decode(x):
    x=np.clip(x,LO,HI); return (x[:11],tuple(x[11:15]) if USE_HOVER else None)
def one(args):
    x,kind,payload=args
    p,hv=decode(x); tr=PE.build_sit(p,hv)
    if kind=='R':
        name,rand=payload; c=dict(rand=rand,seed=0,noise=0.0); y=0.0; lg=name
    else:
        c,y=payload; lg=None
    r=bk.rollout(tr,c,y,None,log=lg,t_max=9.0,hold=0.0,keep=True); L=r.pop('L'); t=L['t']; w=(t>1.6)&(t<3.5)
    tl=L['tilt'][t>3.5]
    sit=bool(r['zmax']>0.12 and (L['tilt'][t>3.5]<40).all())
    return sit,float(L['vland'][w].max()),float(L['legf'][w].max()),float(L['acc'][w].max()),r['t_floor'],float(L['tilt'][-1])
def evalx(pool,x,detail=False):
    jobs=[(x,'R',v) for v in h6.RV]+[(x,'M',c) for c in cs]
    R=pool.map(one,jobs)
    RR,RM=R[:len(h6.RV)],R[len(h6.RV):]
    nfail=sum(not r[0] for r in R)
    vl=np.mean([min(r[1],3.0) for r in RR]); vm=np.mean([min(r[1],3.0) for r in RM])
    lf=np.mean([r[2] for r in RR])/200; acc=np.mean([r[3] for r in RR])/10
    # keep the hands off the floor as much as possible too
    tfl=np.mean([r[4] for r in R])
    J=4*nfail+3*vl+1.0*vm+lf+0.5*acc+0.3*tfl
    if detail: return J,dict(nfail=nfail,vlandR=vl,vlandM=vm,legF=lf*200,accR=acc*10,tfl=tfl)
    return J
if __name__=='__main__':
    pool=Pool(NP)
    J0,d0=evalx(pool,base_p,True); print('base',J0,d0,flush=True)
    es=cma.CMAEvolutionStrategy((base_p-LO)/(HI-LO),0.2,dict(popsize=12,bounds=[0,1],seed=3,verbose=-9))
    best=(J0,base_p)
    for g in range(GENS):
        X=es.ask(); F=[]
        for x in X:
            xx=LO+np.array(x)*(HI-LO); F.append(evalx(pool,xx))
        es.tell(X,F)
        i=int(np.argmin(F))
        if F[i]<best[0]: best=(F[i],LO+np.array(X[i])*(HI-LO))
        print(g,round(min(F),2),round(best[0],2),flush=True)
        json.dump(dict(J=best[0],x=best[1].tolist(),hover=USE_HOVER),open(OUT,'w'))
    J,d=evalx(pool,best[1],True); print('best',J,d,np.round(best[1],3))
