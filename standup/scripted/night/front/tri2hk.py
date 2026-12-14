import sys,json; sys.path.insert(0,'night/front')
from static_gen import *
import tripod as TR
from pose_lab import run_from, contacts
G=gains(arm=3.0,leg=2.0,waist=4.0)
d=json.load(open(OUT+'tripod2.json')); qt=TR.build(np.array(d['x']))
import hk3 as H3
d=json.load(open(OUT+(sys.argv[2] if len(sys.argv)>2 else 'hk3')+'.json')); qh=H3.build(np.array(d['x']))
T=float(sys.argv[1]) if len(sys.argv)>1 else 6.0
mid=0.5*(qt+qh)
keys=[(1.0,qt,G),(1.0+T/2,mid,G),(1.0+T,qh,G),(3.0+T,qh,G)]
def cb(sim,t):
    if abs(t*2-round(t*2))<1e-6 and t>=1.0:
        print('%.1f z %.2f tilt %.0f'%(t,sim.pelvis_z(),sim.tilt_deg()),[round(v,2) for v in TR.geom(sim)],{k.replace('floor:','').replace('_link',''):v for k,v in contacts(sim).items()})
sim,mon,L=run_from(qt,keys,pitch=80.0,z0=0.5,gain0=G,cb=cb,sheet=OUT+'tri2hk.png',every=1.0)
