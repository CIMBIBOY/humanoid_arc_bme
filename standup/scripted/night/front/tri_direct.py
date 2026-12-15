import sys,json; sys.argv=['x']+sys.argv[1:]
sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
import stage2 as S, tripod as TR
from hf_front import *
from pose_lab import contacts
name=sys.argv[1] if len(sys.argv)>1 else 'tripod2'; mv=float(sys.argv[2]) if len(sys.argv)>2 else 2.5
keys0,t0,q0=S.make_prefix()
d=json.load(open(S.OUT+name+'.json')); qt=TR.build(np.array(d['x'])); qt=mkpose(base=q0,**{n:float(v) for (n,_,_,_),v in zip(TR.P,d['x'])})
keys=keys0+[(t0+mv,qt,S.G),(t0+mv+2.0,qt,S.G)]
for i,(c,yaw) in enumerate(conds(101,4)):
    def cb(sim,t):
        pass
    sim,mon,L=rollout_keys(keys,c,yaw,sheet=S.OUT+'tri_direct%d.png'%i if i==0 else None,every=1.0,cb=cb)
    print(i,'z %.2f tilt %.0f'%(sim.pelvis_z(),sim.tilt_deg()),[round(v,2) for v in TR.geom(sim)],contacts(sim),'tf',np.array(L['tf'])[-1],'dz',round(abs(L['z'][-1]-L['z'][-25]),4))
