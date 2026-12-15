import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from pose_lab import *
import cma, json, time
from hf_floor import gains
from multiprocessing import Pool
# params: shoulder pitch, roll, yaw, elbow, wrist pitch, wrist roll, ankle
NAMES=['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_pitch','wrist_roll','ankle_pitch']
LO=np.array([-2.6,0.0,-1.0,-1.0,-1.5,-1.5,-0.4]); HI=np.array([0.5,1.5,1.0,2.0,1.5,1.5,0.5])
def build(x):
    return mkpose(**{n:float(v) for n,v in zip(NAMES,x)}, knee=0.05)
def cost(x):
    q=build(x)
    sim,mon,L=settle(q,90.0,0.20,T=1.2,gain=gains(arm=3.0,leg=2.0,waist=4.0))
    s=mon.summary()
    tz=body_pos(sim,'torso_link')[2]; z=sim.pelvis_z()
    dz=abs(L['z'][-1]-L['z'][-20])
    tau=np.abs(np.array(L['tau'][-10:])).mean(0)/EFF
    c=-8*min(tz,0.2) + 3*max(0,0.04-s['min_clear'])*10 + 4*s['t_floor'] + 8*s['t_self'] + 10*dz + 2*max(0,tau[15:29].max()-0.5)
    return c, dict(tz=round(tz,3),z=round(z,3),clear=s['min_clear'],tf=s['t_floor'],ts=s['t_self'],tilt=round(sim.tilt_deg(),1),tau=round(float(tau[15:29].max()),2))
def ev(x): return cost(np.asarray(x))
if __name__=='__main__':
    x0=np.array([-1.5,0.2,0.0,0.5,0.8,0.0,0.3]); u0=(x0-LO)/(HI-LO)
    es=cma.CMAEvolutionStrategy(u0,0.2,{'bounds':[0,1],'popsize':18,'seed':1,'verbose':-9}); pool=Pool(6); best=(1e9,None)
    for g in range(int(sys.argv[1])):
        us=es.ask(); xs=[LO+np.asarray(u)*(HI-LO) for u in us]; res=pool.map(ev,xs); fs=[r[0] for r in res]; es.tell(us,fs)
        k=int(np.argmin(fs))
        if fs[k]<best[0]: best=(fs[k],xs[k],res[k][1])
        print(g,round(min(fs),2),res[k][1],np.round(xs[k],2).tolist(),flush=True)
    json.dump({'x':best[1].tolist(),'info':best[2]},open((__import__('os').environ['ARC_SCRATCH_DIR'] + '/night/front/sphinx.json'),'w'))
