import sys, json; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands'))
import numpy as np, planedit as PE
from player_core import load_traj
# python mk_s.py arm.json out.npz [base.npz]
KN=(0.5,0.8,1.0,1.2,1.5,2.0,2.6,3.5,5.0,6.5,8.5)
B=load_traj(sys.argv[3] if len(sys.argv)>3 else 'traj/getup_back_v1.npz'); x=np.array(json.load(open(sys.argv[1]))['x'])
PE.save(PE.arm_edit2(B,x.reshape(-1,3),anchors=KN,ramp0=0.2),sys.argv[2])
