import numpy as np, mujoco
from gsim import Sim, J
from explore import pose
sim=Sim(); m,d=sim.m,sim.d
def fk(q):
    d.qpos[:]=0; d.qpos[3]=1; d.qpos[2]=1; d.qpos[sim.qadr]=q; mujoco.mj_kinematics(m,d)
    out={}
    for b in ["left_elbow_link","left_wrist_yaw_link","left_knee_link","left_ankle_roll_link","torso_link"]:
        out[b]=np.round(d.xpos[m.body(b).id]-[0,0,1],2)
    return out
for lab,q in [("zero",np.zeros(29)),("shp+0.9",pose(np.zeros(29),both_shoulder_pitch=0.9)),("shp-1.5",pose(np.zeros(29),both_shoulder_pitch=-1.5)),
  ("elb1.5",pose(np.zeros(29),both_elbow=1.5)),("shr+0.5",pose(np.zeros(29),both_shoulder_roll=0.5)),("waistp+0.24",pose(np.zeros(29),waist_pitch=0.24)),("hip-1",pose(np.zeros(29),both_hip_pitch=-1.0)),("ank-0.5",pose(np.zeros(29),both_ankle_pitch=-0.5))]:
    print(lab, fk(q))
# toe direction
d.qpos[sim.qadr]=0; mujoco.mj_kinematics(m,d); print("ankle roll R", np.round(d.xmat[m.body('left_ankle_roll_link').id].reshape(3,3),2))
