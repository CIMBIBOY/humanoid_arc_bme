import numpy as np, mujoco
from gsim import Sim, place_on_feet, Camera, render_sheet, J
from explore import pose
sim=Sim(); m,d=sim.m,sim.d; cam=Camera(m)
fr=[]
for lab,q in [("zero",np.zeros(29)),("shp+0.9 elb1.5 waistp+0.24",pose(np.zeros(29),both_shoulder_pitch=0.9,both_elbow=1.5,waist_pitch=0.24)),
              ("shp-1.5 shr+0.5",pose(np.zeros(29),both_shoulder_pitch=-1.5,both_shoulder_roll=0.5)),
              ("hip-1.0 knee1.0 ank-0.5 wristp+1",pose(np.zeros(29),left_hip_pitch=-1.0,left_knee=1.0,left_ankle_pitch=-0.5,both_wrist_pitch=1.0,both_elbow=1.0))]:
    place_on_feet(m,d,sim.qadr,q); mujoco.mj_forward(m,d)
    fr.append((cam.shot(sim,az=90),lab+" side")); fr.append((cam.shot(sim,az=180),lab+" front?"))
render_sheet(fr,"frames/signs.png",cols=4)
