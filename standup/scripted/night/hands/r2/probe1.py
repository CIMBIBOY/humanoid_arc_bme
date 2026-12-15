import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands'))
import bk, numpy as np, mujoco
from player_core import load_traj
tr=load_traj('traj/getup_back_v1.npz'); cs,asym=bk.set_conditions('E0')
names=['left_hand_index_1_link','left_wrist_yaw_link','left_elbow_link','left_shoulder_pitch_link','left_knee_link','pelvis','left_hip_pitch_link']
rows=[]
def probe(sim,t,cmd):
    if 1.0<=t<=1.7 and abs(t*50-round(t*50))<1e-6 and int(round(t*50))%2==0:
        m,d=sim.m,sim.d
        z={n:float(d.xpos[m.body(n).id][2]) for n in names}
        rows.append((t,z,sim.tilt_deg(),cmd['q'][15]))
r=bk.rollout(tr,*cs[0],asym,keep=False,t_max=1.8,hold=0,probe=probe)
for t,z,ti,q in rows: print('%.2f tilt %3.0f q_shp_cmd %.2f '%(t,ti,q)+' '.join('%s %.2f'%(k[:14],v) for k,v in z.items()))
