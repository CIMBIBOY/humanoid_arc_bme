import sys; sys.path.insert(0,'night/front')
from pose_lab import *
import hf_plan as HP
q=HP.Q_SQ
print(np.round(q,2).tolist())
V=HP.V9
print('rows',V['T'], 'phase names',V['phase_names'])
import numpy as np
ph=V['phase']; 
for i in range(0,V['T'],60): print(i, V['phase_names'][int(ph[i])], np.round(V['q_ref'][i][[0,3,4,14,15,18]],2), V['bal'][i], round(float(V['kp'][i][0]/KP0[0]),2))
sim,mon,L=settle(q,pitch_deg=0,z0=0.6,T=0.1)
# place on feet kinematically instead
from gsim import place_on_feet
sim=Sim({'self_collision':True}); place_on_feet(sim.m,sim.d,sim.qadr,q); mujoco.mj_forward(sim.m,sim.d)
print('pelvis',sim.d.qpos[:3],'tilt',sim.tilt_deg(), 'com',sim.com())
snap(sim,'/media/satiadmin/data0/claude-tmp/claude-1000/s/328327287729/scratchpad/night/front/qsq.png')
