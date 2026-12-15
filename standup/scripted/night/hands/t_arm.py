import sys; sys.path.insert(0,'night/hands')
import bk, numpy as np, mujoco
from player_core import load_traj
tr=load_traj(sys.argv[1]); cs,asym=bk.set_conditions('E0'); c,y=cs[0]
rows=[]
def probe(sim,t,cmd):
    if 1.0<=t<=4.0 and abs(t*50-round(t*50))<1e-6 and int(round(t*50))%5==0:
        m,d=sim.m,sim.d
        zs={}
        for nm in ('left_wrist_yaw_link','left_hand_thumb_2_link','left_hand_middle_1_link','left_elbow_link','left_shoulder_pitch_link','pelvis','torso_link'):
            zs[nm.replace('_link','')[:14]]=round(float(d.xpos[m.body(nm).id][2]),3)
        q=sim.q()
        print(round(t,2),'tilt',round(sim.tilt_deg()),'pz',round(sim.pelvis_z(),2),'armL',np.round(q[15:22],2),zs)
r=bk.rollout(tr,c,y,asym,keep=False,hold=0.5,probe=probe,t_max=4.1)
