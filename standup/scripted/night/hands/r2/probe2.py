import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands'))
import bk, numpy as np
from player_core import load_traj
tr=load_traj('traj/getup_back_v1.npz'); cs,asym=bk.set_conditions('E0')
def probe(sim,t,cmd):
    if t in (0.0,) or (0.0<=t<=1.3 and int(round(t*50))%6==0):
        m,d=sim.m,sim.d; g=lambda n:d.xpos[m.body(n).id]
        print('%.2f q_shp meas %.2f cmd %.2f | shoulder x %.2f z %.2f | hand x %.2f z %.2f | pelvis x %.2f | d.time %.2f'%(t,sim.q()[15],cmd['q'][15],g('left_shoulder_pitch_link')[0],g('left_shoulder_pitch_link')[2],g('left_hand_index_1_link')[0],g('left_hand_index_1_link')[2],g('pelvis')[0],d.time))
bk.rollout(tr,*cs[0],asym,keep=False,t_max=1.4,hold=0,probe=probe)
