import sys; sys.path.insert(0,'/home/satiadmin/isaacsim/wt_night_front/standup/scripted/night/front')
from pose_lab import *
q=sym_pose([-1.5,0,1.9,0.3,0,-1.5,0.1,1.0,0.0])
sim,mon,L=settle(q,pitch_deg=75,z0=0.45)
report(sim,mon,L,'a'); snap(sim,'/media/satiadmin/data0/claude-tmp/claude-1000/s/328327287729/scratchpad/night/front/lab2.png')
