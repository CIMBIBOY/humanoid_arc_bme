"""Round 2: hands-free half-kneel with the front foot planted FAR ahead (xf >= xmin) so the COM lies inside the long foot-knee polygon.
python hk2.py gens [xmin] [out]"""
import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from pose_lab import *
from hf_floor import gains
import cma, json
from multiprocessing import Pool
import tripod as TR
OUT=TR.OUT
YMIN=0.0
P=[('left_hip_pitch',-2.0,-0.6,-1.4),('left_hip_roll',-0.2,0.8,0.2),('left_hip_yaw',-0.5,0.5,0.0),('left_knee',0.6,2.4,1.5),('left_ankle_pitch',-0.87,0.4,-0.4),
   ('right_hip_pitch',-2.5,-1.0,-2.0),('right_hip_roll',-0.6,0.3,-0.1),('right_hip_yaw',-0.8,0.8,0.0),('right_knee',1.6,2.88,2.5),('right_ankle_pitch',-0.4,0.5,0.2),('waist_pitch',-0.24,0.24,0.0),
   ('shoulder_pitch',-1.0,1.5,0.3),('shoulder_roll',0.1,1.2,0.4),('elbow',0.0,1.8,0.8)]
LO=np.array([p[1] for p in P]); HI=np.array([p[2] for p in P]); X0=np.array([p[3] for p in P])
def build(x): return mkpose(**{n:float(v) for (n,_,_,_),v in zip(P,x)})
def cost(a):
    x=np.asarray(a[0]); xmin=a[1]; q=build(x)
    sim,mon,L=settle(q,0.0,0.75,T=2.0,gain=gains(arm=3.0,leg=2.0,waist=4.0))
    s=mon.summary(); z=sim.pelvis_z(); dz=abs(L['z'][-1]-L['z'][-25]); fc=contacts(sim); tau=np.abs(np.array(L['tau'][-10:])).mean(0)/EFF
    xf,nz,xk,xel,roll,yf=TR.geom(sim); tl=sim.tilt_deg()
    nfoot=fc.get('floor:left_ankle_roll_link',0)
    bad=[k for k in fc if not any(h in k for h in ('left_ankle_roll','right_knee','right_ankle_roll','right_hip','pelvis'))]
    pen=10*max(0,YMIN-yf)+3*(nfoot<4)+10*max(0,0.97-nz)+3*(1-('floor:right_knee_link' in fc))+3*len(bad)+30*max(0,xmin-xf)
    c=pen-6*min(z,0.45)+0.08*max(0,tl-15)+20*max(0,0.04-s['min_clear'])+5*s['t_floor']+8*s['t_self']+30*dz+2*max(0,tau.max()-0.7)
    return c,dict(z=round(z,3),tilt=round(tl,1),xf=round(xf,3),xk=round(xk,3),nz=round(nz,3),yf=round(yf,2),nfoot=nfoot,clear=s['min_clear'],ts=s['t_self'],dz=round(dz,4),tau=round(float(tau.max()),2),floor=sorted(fc))
if __name__=='__main__':
    YMIN=float(sys.argv[4]) if len(sys.argv)>4 else 0.0
    gens=int(sys.argv[1]); xmin=float(sys.argv[2]) if len(sys.argv)>2 else 0.30; out=sys.argv[3] if len(sys.argv)>3 else 'hs'
    es=cma.CMAEvolutionStrategy((X0-LO)/(HI-LO),0.25,{'bounds':[0,1],'popsize':18,'seed':4,'verbose':-9}); pool=Pool(6); best=(1e9,)
    for g in range(gens):
        us=es.ask(); xs=[LO+np.asarray(u)*(HI-LO) for u in us]; res=pool.map(cost,[(x,xmin) for x in xs]); fs=[r[0] for r in res]; es.tell(us,fs); k=int(np.argmin(fs))
        if fs[k]<best[0]: best=(fs[k],); json.dump({'x':xs[k].tolist(),'names':[p[0] for p in P],'cost':fs[k],'info':res[k][1]},open(OUT+out+'.json','w'))
        print(g,round(min(fs),2),res[k][1],flush=True)
