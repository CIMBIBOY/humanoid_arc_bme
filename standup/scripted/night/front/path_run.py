import sys,json; sys.path.insert(0,'night/front')
from static_gen import *
import tripod as TR
from pose_lab import run_from, contacts
G=gains(arm=3.0,leg=2.0,waist=4.0)
name=sys.argv[1]; dt=float(sys.argv[2]) if len(sys.argv)>2 else 1.2
d=json.load(open(OUT+name+'.json')); path=[np.array(p) for p in d['path']]
sim0=None
keys=[(1.0,path[0],G)]; t=1.0
for p in path[1:]: t+=dt; keys.append((t,p,G))
keys.append((t+2.0,path[-1],G))
def cb(sim,t):
    if abs(t*2-round(t*2))<1e-6 and t>=0.5:
        print('%.1f z %.2f tilt %.0f'%(t,sim.pelvis_z(),sim.tilt_deg()),[round(v,2) for v in TR.geom(sim)],{k.replace('floor:','').replace('_link',''):v for k,v in contacts(sim).items()})
sim,mon,L=run_from(path[0],keys,pitch=80.0,z0=0.5,gain0=G,cb=cb,sheet=OUT+'path_run.png',every=1.0)
print(mon.summary())
