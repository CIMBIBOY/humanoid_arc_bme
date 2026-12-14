import sys; sys.path.insert(0,'night/front'); import json
from pose_lab import *
from hf_floor import gains
from static_sphinx import build
x=json.load(open('/media/satiadmin/data0/claude-tmp/claude-1000/s/328327287729/scratchpad/night/front/sphinx.json'))['x']
print(np.round(x,2))
q=build(np.array(x))
sim,mon,L=settle(q,90.0,0.20,T=1.2,gain=gains(arm=3.0,leg=2.0,waist=4.0)); report(sim,mon,L,'sphinx')
snap(sim,'/media/satiadmin/data0/claude-tmp/claude-1000/s/328327287729/scratchpad/night/front/sphinx.png',views=((None,-10),(0.0,-10)))
