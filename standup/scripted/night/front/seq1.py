import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted'))
from hf_front import *
G=gains(arm=3.0,leg=2.0,waist=4.0)
arms=dict(shoulder_pitch=-1.34,shoulder_roll=0.04,shoulder_yaw=0.69,elbow=-0.96,wrist_pitch=-0.88,wrist_roll=-1.49)
q1=mkpose(ankle_pitch=0.35,**arms)
q2=mkpose(hip_pitch=-2.3,knee=2.5,ankle_pitch=0.4,**arms)
q3=mkpose(hip_pitch=-2.0,knee=2.8,ankle_pitch=0.4,**arms)
keys=[(2.0,q1,G),(4.5,q2,G),(6.5,q3,G)]
c,yaw=conds(101,20)[0]
sim,mon,L=rollout_keys(keys,c,yaw,sheet=(__import__('os').environ['ARC_SCRATCH_DIR'] + '/night/front/seq1.png'),every=0.5)
print(mon.summary()); print(L['start'])
