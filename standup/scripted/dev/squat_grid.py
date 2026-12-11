import numpy as np, mujoco, itertools
from gsim import Sim, place_on_feet
from explore import pose
sim=Sim(); m,d=sim.m,sim.d
fb=m.body("left_ankle_roll_link").id
res=[]
for knee in [2.0,2.3,2.6,2.8]:
  for ank in [-0.85,-0.7,-0.5]:
    for hip in [-1.6,-2.0,-2.3,-2.5]:
      for sh in [-1.5]:
        q=pose(np.zeros(29),both_knee=knee,both_ankle_pitch=ank,both_hip_pitch=hip,waist_pitch=0.24,both_shoulder_pitch=sh,both_elbow=1.0)
        place_on_feet(m,d,sim.qadr,q)
        com=d.subtree_com[1]; ax=d.xpos[fb][0]
        # pelvis lowest point approx: pelvis body z
        R=d.xmat[1].reshape(3,3); tilt=np.degrees(np.arccos(R[2,2]))
        res.append((knee,ank,hip,round(com[0]-ax,3),round(d.qpos[2],3),round(tilt)))
for r in res: print(r)
