import sys,json; stage=sys.argv[1]; sys.argv=['x']
sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
import stage2 as S
from hf_front import *
from pose_lab import contacts
x=np.array(json.load(open(S.OUT+'stg_%s.json'%stage))['x'])
keys0,t0,q0=S.prefix_for(stage); keys,tend,_=S.stage_keys(keys0,t0,q0,stage,x)
print([round(k[0],1) for k in keys[-5:]])
c,yaw=conds(101,20)[0]
def cb(sim,t):
    if abs(t*2-round(t*2))<1e-6 and t>=t0-0.5:
        print('%.1f z %.2f tilt %.0f'%(t,sim.pelvis_z(),sim.tilt_deg()),{k.replace('floor:','').replace('_link',''):v for k,v in contacts(sim).items()})
sim,mon,L=rollout_keys(keys,c,yaw,sheet=S.OUT+'seq6.png',every=1.0,cb=cb)
