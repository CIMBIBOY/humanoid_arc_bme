import sys; sys.path.insert(0,'.')
from fg_eval import *
import os
S=json.load(open('sets_pelvis.json'))
R=[]
for it in S['D0'][:20]:
    g=make_guard({'cfg':{}}); r=run_episode(cond_of(it),push=(it['J']/it['dur'],it['dur'],math.radians(it['ang'])),body=1,guard=g,T_after=2.5)
    fh=getattr(r['rig'],'first_hand',None)
    R.append((r['hand_ok'],r['t_self'],r['t_floor'],None if fh is None else round(fh[0]-1,2)))
print(os.environ.get('FG_ARM_ROLL'),'hand_ok',sum(x[0] for x in R),'/20 first-contact times',[x[3] for x in R])
