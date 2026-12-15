import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands'))
import bk, numpy as np
from player_core import load_traj
tr=load_traj(sys.argv[1]); cs,asym=bk.set_conditions('E0'); t0,t1=float(sys.argv[2]),float(sys.argv[3])
def probe(sim,t,cmd):
    if t0<=t<=t1 and int(round(t*50))%5==0:
        m,d=sim.m,sim.d; g=lambda n:d.xpos[m.body(n).id]
        h=min(range(m.nbody),key=lambda b: 9 if 'left_hand' not in m.body(b).name else d.xpos[b][2])
        print('%.2f tilt %3.0f q_shp %.2f(cmd %.2f) elb %.2f | shoulder z %.2f elbow z %.2f wrist_yaw z %.2f lowest left hand body %s z %.3f'%(t,sim.tilt_deg(),sim.q()[15],cmd['q'][15],sim.q()[18],g('left_shoulder_pitch_link')[2],g('left_elbow_link')[2],g('left_wrist_yaw_link')[2],m.body(h).name,d.xpos[h][2]))
r=bk.rollout(tr,*cs[0],asym,keep=False,t_max=t1+0.05,hold=0,probe=probe) if False else None
try:
    bk.rollout(tr,*cs[0],asym,keep=False,t_max=t1+0.1,hold=0,probe=probe)
except Exception as e: pass
