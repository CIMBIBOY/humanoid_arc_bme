"""Round 2: hands-free half-kneel with the front foot far ahead, found with a KINEMATIC consistency cost (place_on_feet: left sole flat on the floor; right knee bottom on the floor;
COM inside the foot-knee hull) before the physics settle. python hk3.py gens [xmin] [out] [ymin]"""
import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from pose_lab import *
from hf_floor import gains
from gsim import place_on_feet
import cma, json, mujoco
from scipy.spatial import ConvexHull
from multiprocessing import Pool
import tripod as TR
OUT=TR.OUT
P=[('left_hip_pitch',-2.0,-0.6,-1.4),('left_hip_roll',-0.2,0.8,0.2),('left_hip_yaw',-0.5,0.5,0.0),('left_knee',0.6,2.4,1.5),('left_ankle_pitch',-0.87,0.4,-0.4),
   ('right_hip_pitch',-0.8,0.6,0.0),('right_hip_roll',-0.6,0.3,-0.1),('right_hip_yaw',-0.8,0.8,0.0),('right_knee',0.8,2.8,1.8),('right_ankle_pitch',-0.4,0.5,0.3),('waist_pitch',-0.24,0.24,0.0),
   ('shoulder_pitch',-1.0,1.5,0.3),('shoulder_roll',0.1,1.2,0.4),('elbow',0.0,1.8,0.8)]
LO=np.array([p[1] for p in P]); HI=np.array([p[2] for p in P]); X0=np.array([p[3] for p in P])
def build(x): return mkpose(**{n:float(v) for (n,_,_,_),v in zip(P,x)})
_S={}
def model():
    if 'sim' not in _S: _S['sim']=Sim({'self_collision':True})
    return _S['sim']
def lowest(m,d,body):
    z=1e9
    for g in range(m.ngeom):
        if m.geom_bodyid[g]==m.body(body).id and m.geom_contype[g]+m.geom_conaffinity[g]>0:
            r=max(m.geom_size[g]) if m.geom_type[g] in (2,3) else 0.0      # sphere / capsule radius
            z=min(z,d.geom_xpos[g][2]-(m.geom_size[g][0] if m.geom_type[g] in (2,3) else 0.0))
    return z
def kin(q):
    sim=model(); m,d=sim.m,sim.d
    place_on_feet(m,d,sim.qadr,q,0.0); mujoco.mj_forward(m,d)
    pel=d.xpos[sim.pelvis].copy(); R=d.xmat[sim.pelvis].reshape(3,3)
    tilt=np.degrees(np.arccos(np.clip(R[2,2],-1,1)))
    hh=R[:,0].copy(); hh[2]=0; hh/=np.linalg.norm(hh) if np.linalg.norm(hh)>1e-6 else 1
    zk=lowest(m,d,'right_knee_link'); zs=min(lowest(m,d,'left_ankle_roll_link'),1e9)
    com=d.subtree_com[0].copy()
    lf=d.xpos[m.body('left_ankle_roll_link').id]; Rl=d.xmat[m.body('left_ankle_roll_link').id].reshape(3,3)
    pts=[lf[:2]+Rl[:2,0]*0.12+Rl[:2,1]*s*0.03 for s in (-1,1)]+[lf[:2]-Rl[:2,0]*0.05+Rl[:2,1]*s*0.03 for s in (-1,1)]
    pts+=[d.xpos[m.body('right_knee_link').id][:2]+np.array([0,0]),d.xpos[m.body('right_ankle_roll_link').id][:2]]
    H=ConvexHull(np.array(pts)); margin=float(-np.max(H.equations[:,:2]@com[:2]+H.equations[:,2]))
    xf=float((lf-pel)@hh); lat=np.array([-hh[1],hh[0],0]); yf=float((lf-pel)@lat)
    return dict(zk=zk,tilt=float(tilt),margin=margin,xf=xf,yf=yf,pz=float(pel[2]))
def kcost(x,xmin,ymin):
    k=kin(build(x))
    return 40*abs(k['zk'])+0.1*max(0,k['tilt']-12)+100*max(0,0.04-k['margin'])+30*max(0,xmin-k['xf'])+10*max(0,ymin-k['yf'])-3*min(k['pz'],0.5),k
def cost(a):
    x=np.asarray(a[0]); xmin,ymin=a[1],a[2]
    kc,k=kcost(x,xmin,ymin)
    if kc>3.0: return kc+20,dict(k={a:round(b,3) for a,b in k.items()})
    q=build(x); sim,mon,L=settle_feet(q,T=2.0,gain=gains(arm=3.0,leg=2.0,waist=4.0))
    s=mon.summary(); z=sim.pelvis_z(); dz=abs(L['z'][-1]-L['z'][-25]); fc=contacts(sim); tau=np.abs(np.array(L['tau'][-10:])).mean(0)/EFF; tl=sim.tilt_deg()
    nfoot=fc.get('floor:left_ankle_roll_link',0)
    bad=[k2 for k2 in fc if not any(h in k2 for h in ('left_ankle_roll','right_knee','right_ankle_roll'))]
    c=kc+3*(nfoot<4)+3*(1-('floor:right_knee_link' in fc))+3*len(bad)-6*min(z,0.55)+0.08*max(0,tl-15)+20*max(0,0.04-s['min_clear'])+5*s['t_floor']+8*s['t_self']+30*dz+2*max(0,tau.max()-0.7)
    return c,dict(z=round(z,3),tilt=round(tl,1),dz=round(dz,4),nfoot=nfoot,tau=round(float(tau.max()),2),floor=sorted(fc),k={a:round(b,3) for a,b in k.items()})
if __name__=='__main__':
    gens=int(sys.argv[1]); xmin=float(sys.argv[2]) if len(sys.argv)>2 else 0.22; out=sys.argv[3] if len(sys.argv)>3 else 'hk3'; ymin=float(sys.argv[4]) if len(sys.argv)>4 else 0.0
    es=cma.CMAEvolutionStrategy((X0-LO)/(HI-LO),0.3,{'bounds':[0,1],'popsize':24,'seed':5,'verbose':-9}); pool=Pool(6); best=(1e9,)
    for g in range(gens):
        us=es.ask(); xs=[LO+np.asarray(u)*(HI-LO) for u in us]; res=pool.map(cost,[(x,xmin,ymin) for x in xs]); fs=[r[0] for r in res]; es.tell(us,fs); k=int(np.argmin(fs))
        if fs[k]<best[0]: best=(fs[k],); json.dump({'x':xs[k].tolist(),'names':[p[0] for p in P],'cost':fs[k],'info':res[k][1]},open(OUT+out+'.json','w'))
        print(g,round(min(fs),2),res[k][1],flush=True)
