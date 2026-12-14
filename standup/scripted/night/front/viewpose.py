import sys,json; sys.path.insert(0,'night/front')
from static_gen import *
kind=sys.argv[1]; d=json.load(open(OUT+kind+'.json')); print(d['names'],np.round(d['x'],2).tolist(),d['info'])
q=build(kind,np.array(d['x'])); sp=SPEC[kind]
sim,mon,L=(settle_feet(q,T=1.5,gain=gains(arm=3.0,leg=2.0,waist=4.0)) if sp.get('feet') else settle(q,sp['pitch'],sp['z0'],T=1.5,gain=gains(arm=3.0,leg=2.0,waist=4.0))); report(sim,mon,L,kind)
snap(sim,OUT+kind+'.png',views=((None,-8),(90.0,-8)))
