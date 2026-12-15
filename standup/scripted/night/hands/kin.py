"""kinematic arm-pose search at recorded states: given qpos snapshots of a rollout (t = 2.3 ...), find the smallest symmetric arm change (pitch, roll, elbow, wrist pitch)
that gives floor clearance >= mf and hand-robot distance >= ms."""
import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import bk, numpy as np, mujoco, clr, cma
from player_core import load_traj
JR={0:(15,22,1.0),1:(16,23,-1.0),2:(18,25,1.0),3:(20,27,1.0)}
def snapshots(trpath,times,name='E0',idx=0):
    tr=load_traj(trpath); cs,asym=bk.set_conditions(name); c,y=cs[idx]; S={}
    def probe(sim,t,cmd):
        for tt in times:
            if abs(t-tt)<0.01: S[tt]=(sim.d.qpos.copy(),sim.q().copy())
    bk.rollout(tr,c,y,asym,keep=False,hold=0.1,probe=probe,t_max=max(times)+0.05)
    return S,(c,y,asym)
def clearance(sim,qpos,qarm,cl):
    d=sim.d; d.qpos[:]=qpos
    for k,(jl,jr,sg) in JR.items(): pass
    d.qpos[sim.qadr]=qarm
    mujoco.mj_kinematics(sim.m,d); mujoco.mj_comPos(sim.m,d)
    df,ds=cl.measure(sim)
    return df,ds
def solve(sim,qpos,q29,mf=0.03,ms=0.01,sigma=0.3,seed=1):
    cl=clr.Clr(mf,margin_s=ms)
    clr.topo(sim.m)
    def qa(x):
        q=q29.copy()
        for k,(jl,jr,sg) in JR.items(): q[jl]+=x[k]; q[jr]+=sg*x[k]
        return q
    def cost(x):
        df,ds=clearance(sim,qpos,qa(x),cl)
        pen=max(0,mf-df)*50+sum(max(0,ms-v) for v in ds.values())*50
        return pen+np.sum(np.abs(x))*0.2
    es=cma.CMAEvolutionStrategy(np.zeros(4),sigma,dict(popsize=16,seed=seed,verbose=-9,bounds=[[-1.5,-1.0,-1.0,-1.0],[1.8,1.0,1.5,1.0]]))
    best=(cost(np.zeros(4)),np.zeros(4))
    for g in range(40):
        X=es.ask(); F=[cost(x) for x in X]; es.tell(X,F)
        i=int(np.argmin(F))
        if F[i]<best[0]: best=(F[i],np.array(X[i]))
    df,ds=clearance(sim,qpos,qa(best[1]),cl)
    return best,df,min(ds.values()) if ds else 9.9
if __name__=='__main__':
    times=[2.3,2.5,2.7,3.0,3.5,4.0]
    S,(c,y,asym)=snapshots(sys.argv[1],times)
    sim=bk.make_sim(c,y,asym)
    for t in times:
        qpos,q29=S[t]
        d0=clearance(sim,qpos,q29,clr.Clr(0.03,margin_s=0.01)); 
        (J,x),df,dsm=solve(sim,qpos,q29)
        print(t,'base: floor %.3f selfmin %.3f'%(d0[0],min(d0[1].values()) if d0[1] else 9.9),'| solved dq',np.round(x,2),'floor %.3f selfmin %.3f'%(df,dsm),'q arm',np.round(q29[15:22],2))
