import sys,json; sys.path.insert(0,'night/front')
from static_gen import *
from pose_lab import run_from
from gsim import DEFAULT
d=json.load(open(OUT+'hk.json')); qh=build('hk',np.array(d['x']))
G=gains(arm=2.0,leg=2.0,waist=4.0)
keys=[(4.0,DEFAULT.copy(),G),(5.0,DEFAULT.copy(),G)]
sim,mon,L=run_from(qh,keys,sheet=OUT+'hk2stand.png',every=0.5,gain0=G)
print(mon.summary()['t_floor'],sim.pelvis_z(),sim.tilt_deg())
