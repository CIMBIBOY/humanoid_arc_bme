import sys; sys.path.insert(0,'night/front')
from pose_lab import *
c,yaw=H.conditions(101,20,cal=True)[0]
c['rand']['self_collision']=True
sim=Sim(c['rand']); rng=np.random.default_rng(c['seed']); sim.reset_prone(rng,joint_noise=0.0,yaw=0.0)
print(sim.d.qpos[:3], sim.tilt_deg())
d=sim.d; m=sim.m
for n in ['pelvis','torso_link','left_shoulder_pitch_link','left_elbow_link','left_wrist_yaw_link','left_knee_link','left_ankle_roll_link','left_hand_middle_1_link']:
    print(n,np.round(d.xpos[m.body(n).id],3))
snap(sim,'/media/satiadmin/data0/claude-tmp/claude-1000/s/328327287729/scratchpad/night/front/prone0.png',views=((None,-10),(90,-10)))
