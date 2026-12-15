import sys,json; sys.path.insert(0,'night/front')
import tripod as T
from pose_lab import *
d=json.load(open(T.OUT+(sys.argv[1] if len(sys.argv)>1 else 'tripod')+'.json')); q=T.build(np.array(d['x']))
sim,mon,L=settle(q,80.0,0.5,T=1.5,gain=gains(arm=3.0,leg=2.0,waist=4.0)); report(sim,mon,L,'tri')
snap(sim,T.OUT+'tripod.png',views=((None,-8),(90.0,-8)))
print(T.geom(sim))
