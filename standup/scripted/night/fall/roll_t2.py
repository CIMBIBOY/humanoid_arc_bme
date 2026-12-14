import sys; sys.path.insert(0,'.')
from roll_t import *
it=SETS['D0'][2]
g=make_guard({'cfg':{'passive':True,'roll_pose':roll_pose().tolist()}})
r=run_episode(cond_of(it),push=(it['J']/it['dur'],it['dur'],math.radians(it['ang'])),guard=g,T_after=7.0,log=True)
L=r['L']; 
for k in range(0,len(L['state']),10): print(round(k*0.02-1.0,2),L['state'][k],round(L['tilt'][k],1),round(L['z'][k],2))
