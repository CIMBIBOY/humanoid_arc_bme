import sys; sys.path.insert(0,'.')
from fg_eval import *
import os
S=json.load(open('sets_pelvis.json'))
R=[]
for it in S['D0'][:10]:
    r=run_episode(cond_of(it),push=(it['J']/it['dur'],it['dur'],math.radians(it['ang'])),body=1,guard=make_guard({'cfg':{}}),T_after=1.2)
    R.append((r['t_self'],r['t_floor']))
print('wrist',os.environ.get('FG_WRIST'),os.environ.get('FG_WP'),os.environ.get('FG_WY'),'self time mean',round(np.mean([x[0] for x in R]),3),'n self==0',sum(x[0]==0 for x in R),flush=True)
