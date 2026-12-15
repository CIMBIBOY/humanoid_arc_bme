import sys,json; sys.path.insert(0,'night/front')
from static_gen import *
from pose_lab import run_from, contacts
d=json.load(open(OUT+'kneel.json')); qk=build('kneel',np.array(d['x']))
G=gains(arm=3.0,leg=2.0,waist=4.0)
a=float(sys.argv[1]); b=float(sys.argv[2])   # left_hip_roll, right_hip_roll
q1=qk.copy(); q1[J['left_hip_roll']]=a; q1[J['right_hip_roll']]=b
keys=[(2.0,qk,G),(4.0,q1,G),(8.0,q1,G)]
def cb(sim,t):
    if abs(t*10-round(t*10))<1e-6 and 3.2<=t<=4.4:
        m=sim.m; d=sim.d; kr=d.xpos[m.body('right_knee_link').id]; kl=d.xpos[m.body('left_knee_link').id]; c=sim.com()
        from balance import quat_to_rot
        R=quat_to_rot(sim.d.qpos[3:7].copy()); roll=np.arctan2(R[2,1],R[2,2])
        print('%.1f z %.2f tilt %.0f roll %.3f comy-rk %.3f comy-lk %.3f'%(t,sim.pelvis_z(),sim.tilt_deg(),roll,c[1]-kr[1],c[1]-kl[1]),{k.replace('floor:','').replace('_link',''):v for k,v in contacts(sim).items()})
vec=np.zeros(29); vec[J['left_hip_roll']]=1; vec[J['right_hip_roll']]=1
fb=dict(t0=2.0,t1=9.0,k=float(sys.argv[3]),kd=float(sys.argv[4]),cap=0.3,vec=vec) if len(sys.argv)>3 else None
sim,mon,L=run_from(qk,keys,gain0=G,cb=cb,fb=fb)
