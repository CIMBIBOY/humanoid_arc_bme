import sys,json; sys.path.insert(0,'night/front')
from static_gen import *
for kind in ('allfours','hkfa','sqfa'):
    d=json.load(open(OUT+kind+'.json')); q=build(kind,np.array(d['x'])); sp=SPEC[kind]
    sim,mon,L=settle(q,sp['pitch'],sp['z0'],T=1.5,gain=gains(arm=3.0,leg=2.0,waist=4.0))
    m,dd=sim.m,sim.d
    h=dd.xpos[m.body('torso_link').id]-dd.xpos[sim.pelvis]; h[2]=0; h/=np.linalg.norm(h)
    o=dd.xpos[sim.pelvis]
    print(kind,'COM along-head %.2f z %.2f'%((sim.com()-o)@h,sim.com()[2]))
    for n in ['left_elbow_link','left_shoulder_pitch_link','torso_link','pelvis','left_hip_pitch_link','left_knee_link','left_ankle_roll_link','right_knee_link','right_ankle_roll_link','left_wrist_yaw_link']:
        p=dd.xpos[m.body(n).id]; print('   %-26s x %.2f z %.2f'%(n,(p-o)@h,p[2]))
