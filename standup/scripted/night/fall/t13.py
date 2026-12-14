import sys; sys.path.insert(0,'.')
from fg_eval import *
import os
S=json.load(open(os.environ['FG_SETS']))
it=[x for x in S['D0'] if 70<x['ang']<110][0]
g=make_guard({'cfg':{}}); orig=g.step; rows=[]
def st(t,q,dq,quat,gyro,tau=None,q_cmd=None):
    o=orig(t,q,dq,quat,gyro,tau,q_cmd)
    rows.append((round(t-1,2),g.stepping,round(g._vrel,3),g.feat.get('tilt'),g.feat.get('sd')))
    return o
g.step=st
r=run_episode(cond_of(it),push=(it['J']/it['dur'],it['dur'],math.radians(it['ang'])),body=it.get('body',0),guard=g,T_after=1.5)
for x in rows[45:90:3]: print(x)
print(r['t_fire'],g.reason)
