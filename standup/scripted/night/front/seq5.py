import sys,json; sys.argv=['x']
sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
import stage_cma as SC
from hf_front import *
from pose_lab import contacts
stage='rel'
x=np.array(json.load(open(SC.OUT+'stage_rel.json'))['x'])
keys0,t0,q0=SC.prefix_for('rel'); keys,tend,_=SC.stage_keys(keys0,t0,q0,'rel',x)
print([round(k[0],1) for k in keys], x[-2:])
c,yaw=conds(101,20)[0]
def cb(sim,t):
    if abs(t*2-round(t*2))<1e-6 and t>=t0-0.5:
        d=sim.d;m=sim.m
        print('%.1f z %.2f tilt %.0f'%(t,sim.pelvis_z(),sim.tilt_deg()),{k.replace('floor:','').replace('_link',''):v for k,v in contacts(sim).items()})
sim,mon,L=rollout_keys(keys,c,yaw,sheet=SC.OUT+'seq5.png',every=1.0,cb=cb)
print({k:v for k,v in mon.summary().items() if k!='self_pairs'})
