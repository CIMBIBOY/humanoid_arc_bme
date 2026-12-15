import sys,json; sys.path.insert(0,'night/front')
from static_gen import *
from pose_lab import run_from, contacts
import hf_plan as HP
d=json.load(open(OUT+'seiza.json')); qs=build('seiza',np.array(d['x']))
G=gains(arm=3.0,leg=2.0,waist=4.0); GS=HP.KP_SQ.copy()
qmid=qs.copy()
T=float(sys.argv[1]) if len(sys.argv)>1 else 3.0
keys=[(T,HP.Q_SQ.copy(),GS),(T+1.5,HP.Q_SQ.copy(),GS)]
def cb(sim,t):
    if abs(t*2-round(t*2))<1e-6: print('%.1f z %.2f tilt %.0f'%(t,sim.pelvis_z(),sim.tilt_deg()),{k.replace('floor:','').replace('_link',''):v for k,v in contacts(sim).items()})
sim,mon,L=run_from(qs,keys,sheet=OUT+'seiza2sq.png',every=0.5,gain0=G,cb=cb)
