import sys,json; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted')); sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from hf_front import *
import static_gen as SG
G=gains(arm=3.0,leg=2.0,waist=4.0)
d=json.load(open(SG.OUT+'allfours.json')); qA=SG.build('allfours',np.array(d['x']))
arms=dict(shoulder_pitch=-1.34,shoulder_roll=0.04,shoulder_yaw=0.69,elbow=-0.96,wrist_pitch=-0.88,wrist_roll=-1.49)
q1=mkpose(ankle_pitch=0.0,**arms)
keys=[(2.0,q1,G),(6.0,qA,G),(8.0,qA,G)]
c,yaw=conds(101,20)[0]
sim,mon,L=rollout_keys(keys,c,yaw,sheet=SG.OUT+'seq3.png',every=0.5)
print(mon.summary())
tf=np.array(L['tf']); ts=np.array(L['ts'])
for t in range(0,len(tf),25): print('t %.1f tf %.2f ts %.2f z %.2f'%(t*0.02,tf[t],ts[t],L['z'][t]))
