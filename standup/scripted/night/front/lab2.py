import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from pose_lab import *
q=sym_pose([-1.5,0,1.9,0.3,0,-1.5,0.1,1.0,0.0])
sim,mon,L=settle(q,pitch_deg=75,z0=0.45)
report(sim,mon,L,'a'); snap(sim,(__import__('os').environ['ARC_SCRATCH_DIR'] + '/night/front/lab2.png'))
