"""Round 2: kinematic continuation (quasi-static path) tripod -> hands-free half-kneel. Each step: left sole flat (place_on_feet), right knee bottom on the floor,
COM inside the support hull (left foot corners + right knee + right toe + elbows while they are down), pelvis tilt target T_k, hands >= 5 cm above the floor,
small joint change from the previous step. python kinpath.py [steps] [out]"""
import sys,json; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from pose_lab import *
from gsim import place_on_feet, J
import cma, mujoco
from scipy.spatial import ConvexHull
import tripod as TR, hk3 as H3
OUT=TR.OUT
VAR=[0,1,2,3,4, 6,7,8,9,10, 12,13,14, 15,16,17,18,19,20, 22,23,24,25,26,27]
LOW=None
def geoms_low(m,d,body):
    z=1e9
    for g in range(m.ngeom):
        if m.geom_bodyid[g]==m.body(body).id and m.geom_contype[g]+m.geom_conaffinity[g]>0:
            r=m.geom_size[g][0] if m.geom_type[g] in (2,3) else 0.0
            z=min(z,d.geom_xpos[g][2]-r)
    return z
def evalk(q,elbows_down):
    sim=H3.model(); m,d=sim.m,sim.d
    place_on_feet(m,d,sim.qadr,np.clip(q,sim.lo,sim.hi),0.0); mujoco.mj_forward(m,d)
    pel=d.xpos[sim.pelvis]; R=d.xmat[sim.pelvis].reshape(3,3); tilt=float(np.degrees(np.arccos(np.clip(R[2,2],-1,1))))
    com=d.subtree_com[0]
    lf=d.xpos[m.body('left_ankle_roll_link').id]; Rl=d.xmat[m.body('left_ankle_roll_link').id].reshape(3,3)
    pts=[lf[:2]+Rl[:2,0]*0.12+Rl[:2,1]*s*0.03 for s in (-1,1)]+[lf[:2]-Rl[:2,0]*0.05+Rl[:2,1]*s*0.03 for s in (-1,1)]
    kn=d.xpos[m.body('right_knee_link').id][:2].copy()
    pts+=[kn,d.xpos[m.body('right_ankle_roll_link').id][:2]]
    if elbows_down: pts+=[d.xpos[m.body(n).id][:2] for n in ('left_elbow_link','right_elbow_link')]
    hull=ConvexHull(np.array(pts)); margin=float(-np.max(hull.equations[:,:2]@com[:2]+hull.equations[:,2]))
    zk=geoms_low(m,d,'right_knee_link')
    zh=min(geoms_low(m,d,m.body(i).name) for i in range(m.nbody) if any(h in m.body(i).name for h in ('hand','wrist_pitch','wrist_yaw')))
    zel=max(geoms_low(m,d,'left_elbow_link'),geoms_low(m,d,'right_elbow_link')) if elbows_down else 0.0
    pen=0.0
    allowed=('left_ankle_roll','right_knee','right_ankle_roll')+(('left_elbow','right_elbow','shoulder_yaw') if elbows_down else ())
    for i in range(d.ncon):
        c=d.contact[i]; b1=m.geom_bodyid[c.geom1]; b2=m.geom_bodyid[c.geom2]
        if b1==0 or b2==0:
            nm=m.body(b2 if b1==0 else b1).name
            if c.dist<-0.002 and not any(a in nm for a in allowed): pen+=-c.dist
            elif c.dist<0.004 and not any(a in nm for a in allowed): pen+=0.05
    return dict(pen=pen,tilt=tilt,margin=margin,zk=zk,zh=zh,zel=zel,kn=kn,pz=float(pel[2]),com=com.copy())
def step_cost(x,q_prev,T,elbows_down,kn_prev):
    q=q_prev.copy(); q[VAR]=x
    k=evalk(q,elbows_down)
    c=40*abs(k['zk'])+abs(k['tilt']-T)/8+100*max(0,0.045-k['margin'])+5*np.linalg.norm(k['kn']-kn_prev)*0+30*max(0,0.05-k['zh'])+(40*k['zel'] if elbows_down else 0)+0.3*float(np.sum((x-q_prev[VAR])**2))+200*k['pen']+20*max(0,0.28-k['pz'])
    return c,k
def solve(q_prev,T,elbows_down,kn_prev,gens=60,seed=1):
    sim=H3.model(); lo=sim.lo[VAR]; hi=sim.hi[VAR]; x0=q_prev[VAR]
    lo2=np.maximum(lo,x0-0.35); hi2=np.minimum(hi,x0+0.35)
    es=cma.CMAEvolutionStrategy((x0-lo2)/(hi2-lo2+1e-9),0.15,{'bounds':[0,1],'popsize':24,'seed':seed,'verbose':-9}); best=(1e9,None,None)
    for g in range(gens):
        us=es.ask(); xs=[lo2+np.asarray(u)*(hi2-lo2) for u in us]; cs=[step_cost(x,q_prev,T,elbows_down,kn_prev) for x in xs]; es.tell(us,[c[0] for c in cs]); k=int(np.argmin([c[0] for c in cs]))
        if cs[k][0]<best[0]: best=(cs[k][0],xs[k],cs[k][1])
    q=q_prev.copy(); q[VAR]=best[1]; return q,best[0],best[2]
if __name__=='__main__':
    tril=json.load(open(OUT+'tripod2.json')); q=TR.build(np.array(tril['x']))
    sim=H3.model(); q=np.clip(q,sim.lo,sim.hi)
    k0=evalk(q,True); print('start',{a:(np.round(b,3) if not isinstance(b,float) else round(b,3)) for a,b in k0.items()})
    Ts=[float(v) for v in (sys.argv[1].split(',') if len(sys.argv)>1 else '96,88,80,70,60,50,40,30,22,15,10'.split(','))]
    path=[q.copy()]; info=[]
    for i,T in enumerate(Ts[1:]):
        ed = T>=55
        q,c,k=solve(q,T,ed,k0['kn']); path.append(q.copy()); info.append((T,round(k['pen'],3),round(c,2),round(k['tilt'],1),round(k['margin'],3),round(k['zk'],3),round(k['zh'],3),round(k['pz'],3)))
        print(info[-1],flush=True)
    json.dump({'path':[p.tolist() for p in path],'T':Ts},open(OUT+(sys.argv[2] if len(sys.argv)>2 else 'kinpath')+'.json','w'))
