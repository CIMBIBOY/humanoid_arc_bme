import sys; sys.argv=['x']
exec(open('night/front/seq4.py').read().split("c,yaw=conds")[0])
from pose_lab import contacts
c,yaw=conds(101,20)[0]
def cb(sim,t):
    if abs(t-round(t))<1e-6 and t in (3.0,5.0,8.0,11.0,12.0):
        d=sim.d;m=sim.m
        h=d.xpos[m.body('torso_link').id]-d.xpos[sim.pelvis]; h[2]=0; h/=np.linalg.norm(h); o=d.xpos[sim.pelvis]
        P=lambda n:(d.xpos[m.body(n).id]-o)@h
        print(t,'z %.2f'%sim.pelvis_z(),{k.replace('floor:','').replace('_link',''):v for k,v in contacts(sim).items()},'knee x %.2f z %.2f ank x %.2f z %.2f elbow x %.2f'%(P('left_knee_link'),d.xpos[m.body('left_knee_link').id][2],P('left_ankle_roll_link'),d.xpos[m.body('left_ankle_roll_link').id][2],P('left_elbow_link')))
sim,mon,L=rollout_keys(keys,c,yaw,tend=12.1,cb=cb)
