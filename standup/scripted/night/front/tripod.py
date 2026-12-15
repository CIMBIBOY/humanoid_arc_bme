"""Round 2: forearm-tripod low lunge, static search. Left foot flat 0.3-0.4 m AHEAD of the pelvis (beside the same-side elbow), both elbows + right knee on the floor.
python tripod.py gens [xmin] [out]"""
import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from pose_lab import *
from hf_floor import gains
import cma, json
from multiprocessing import Pool
OUT=(__import__('os').environ['ARC_SCRATCH_DIR'] + '/night/front/')
P=[('left_hip_pitch',-2.3,-0.8,-1.6),('left_hip_roll',-0.2,1.8,0.6),('left_hip_yaw',-0.8,0.8,0.0),('left_knee',0.5,2.4,1.3),('left_ankle_pitch',-0.87,0.52,-0.3),
   ('right_hip_pitch',-2.5,-0.6,-1.6),('right_hip_roll',-0.6,0.2,-0.1),('right_knee',0.8,2.8,1.8),('right_ankle_pitch',-0.4,0.5,0.0),('waist_pitch',-0.24,0.24,0.1),
   ('left_shoulder_pitch',-2.6,0.5,-2.0),('left_shoulder_roll',-0.5,2.0,0.5),('left_shoulder_yaw',-1.5,1.5,0.7),('left_elbow',-1.0,2.0,-0.5),('left_wrist_pitch',-1.5,1.5,-0.5),('left_wrist_roll',-1.5,1.5,-0.5),
   ('right_shoulder_pitch',-2.6,0.5,-2.0),('right_shoulder_roll',-2.0,0.5,-0.5),('right_shoulder_yaw',-1.5,1.5,-0.7),('right_elbow',-1.0,2.0,-0.5),('right_wrist_pitch',-1.5,1.5,-0.5),('right_wrist_roll',-1.5,1.5,0.5)]
LO=np.array([p[1] for p in P]); HI=np.array([p[2] for p in P]); X0=np.array([p[3] for p in P])
XMIN=0.33
def build(x): return mkpose(**{n:float(v) for (n,_,_,_),v in zip(P,x)})
def geom(sim):
    m,d=sim.m,sim.d
    hh=d.xpos[m.body('torso_link').id]-d.xpos[sim.pelvis]; hh[2]=0; hh/=np.linalg.norm(hh)
    lat=np.array([-hh[1],hh[0],0])
    b=m.body('left_ankle_roll_link').id
    xf=float((d.xpos[b]-d.xpos[sim.pelvis])@hh); nz=float(d.xmat[b].reshape(3,3)[2,2])
    kr=d.xpos[m.body('right_knee_link').id]; xk=float((kr-d.xpos[sim.pelvis])@hh)
    el=[d.xpos[m.body(n).id] for n in ('left_elbow_link','right_elbow_link')]
    xel=float(np.mean([(e-d.xpos[sim.pelvis])@hh for e in el]))
    pm=d.xmat[sim.pelvis].reshape(3,3); roll=float(pm[2,1])   # pelvis y axis z-component (lateral tilt)
    yf=float((d.xpos[b]-d.xpos[sim.pelvis])@lat)
    return xf,nz,xk,xel,roll,yf
def cost(a):
    x=np.asarray(a[0]); xmin=a[1]; q=build(x)
    sim,mon,L=settle(q,80.0,0.5,T=1.5,gain=gains(arm=3.0,leg=2.0,waist=4.0))
    s=mon.summary(); z=sim.pelvis_z(); dz=abs(L['z'][-1]-L['z'][-25]); fc=contacts(sim); tau=np.abs(np.array(L['tau'][-10:])).mean(0)/EFF
    xf,nz,xk,xel,roll,yf=geom(sim)
    nfoot=fc.get('floor:left_ankle_roll_link',0)
    bad=[k for k in fc if any(h in k for h in ('hand','wrist','torso','pelvis','hip','left_knee','right_ankle'))]
    arm=int('floor:left_elbow_link' in fc)+int('floor:right_elbow_link' in fc)
    pen=3*(nfoot<4)+10*max(0,0.97-nz)+3*(1-('floor:right_knee_link' in fc))+2*(2-min(arm,2))+2*len(bad)+30*max(0,xmin-xf)+10*max(0,abs(roll)-0.2)+10*max(0,0.15-yf)+10*max(0,yf-0.38)
    c=pen+2*min(z,0.45)*0+20*max(0,0.04-s['min_clear'])+5*s['t_floor']+8*s['t_self']+25*dz+2*max(0,tau[15:29].max()-0.5)+2*max(0,tau[:15].max()-0.8)
    return c,dict(z=round(z,3),tilt=round(sim.tilt_deg(),1),xf=round(xf,3),nz=round(nz,3),xk=round(xk,3),xel=round(xel,3),roll=round(roll,2),yf=round(yf,2),nfoot=nfoot,clear=s['min_clear'],ts=s['t_self'],dz=round(dz,4),tau_a=round(float(tau[15:29].max()),2),tau_l=round(float(tau[:15].max()),2),floor=sorted(fc))
if __name__=='__main__':
    gens=int(sys.argv[1]); xmin=float(sys.argv[2]) if len(sys.argv)>2 else XMIN; out=sys.argv[3] if len(sys.argv)>3 else 'tripod'
    es=cma.CMAEvolutionStrategy((X0-LO)/(HI-LO),0.25,{'bounds':[0,1],'popsize':18,'seed':3,'verbose':-9}); pool=Pool(6); best=(1e9,)
    for g in range(gens):
        us=es.ask(); xs=[LO+np.asarray(u)*(HI-LO) for u in us]; res=pool.map(cost,[(x,xmin) for x in xs]); fs=[r[0] for r in res]; es.tell(us,fs); k=int(np.argmin(fs))
        if fs[k]<best[0]: best=(fs[k],); json.dump({'x':xs[k].tolist(),'names':[p[0] for p in P],'cost':fs[k],'info':res[k][1]},open(OUT+out+'.json','w'))
        print(g,round(min(fs),2),res[k][1],flush=True)
