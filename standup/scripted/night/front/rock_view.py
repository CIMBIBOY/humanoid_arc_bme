import sys,json; sys.path.insert(0,'.'); sys.path.insert(0,'night/front')
from hf_front import *
import cma_rock as CR, static_gen as SG, tripod as TR
from pose_lab import contacts
j=json.load(open(SG.OUT+(sys.argv[1] if len(sys.argv)>1 else 'rock')+'.json')); x=np.array(j['x']); print('x',np.round(x,2))
tr=CR.plan(x,j['pre']); c,yaw=conds(7,2)[0]
def cb(sim,t): pass
r=run_plan(tr,c,yaw,hold=0.0,log=True)
L=r['L']
import numpy as np
import cma_tri as CT
ks=CR.keys_from(x,j['pre']); print('key times',[round(k[0],1) for k in ks])
for k in range(0,len(L['z']),25):
    print('%.1f z%.2f t%.0f gx%.2f'%(k/50,L['z'][k],L['tilt'][k],L['gx'][k]), end=' | ')
print(); print(CR.stats(r))
