import sys,json; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted')); sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from hf_front import *
import static_gen as SG, cma_arm1 as CA
import hf_plan as HP
G=gains(arm=3.0,leg=2.0,waist=4.0)
x=np.array(json.load(open(SG.OUT+'arm1.json'))['x'])
keys=CA.keys_from(x)[:3]            # arms choreography, then allfours at t3
t=keys[-1][0]
def pose(kind): return SG.build(kind,np.array(json.load(open(SG.OUT+kind+'.json'))['x']))
qA=keys[-1][1]; qH=pose('hkfa'); qS=pose('sqfa')
keys.append((t+1.0,qA,G))
keys.append((t+4.0,qH,G)); keys.append((t+5.0,qH,G))
keys.append((t+8.0,qS,G)); keys.append((t+9.0,qS,G))
keys.append((t+12.0,HP.Q_SQ,G)); keys.append((t+13.0,HP.Q_SQ,G))
print([round(k[0],1) for k in keys])
c,yaw=conds(101,20)[0]
sim,mon,L=rollout_keys(keys,c,yaw,sheet=SG.OUT+'seq4.png',every=0.8)
print({k:v for k,v in mon.summary().items() if k!='self_pairs'})
q=np.array(L['q']); 
for tt in (3.0,5.0,8.0,10.0,12.0,15.0):
    i=int(tt/0.02)-1; print(tt, 'hipL %.2f kneeL %.2f ankL %.2f | hipR %.2f kneeR %.2f ankR %.2f'%tuple(q[i][[0,3,4,6,9,10]]))
