import sys; sys.path.insert(0,'.')
from fg_eval import *
import os
S=json.load(open(os.environ['FG_SETS']))
for alpha,conf,marg in ((0.4,2,0.0),(0.7,2,0.0),(0.7,1,0.0),(0.7,1,-0.01)):
    out=[]
    for nm in ('D0','D2'):
        tf=[];mx=[]
        for it in S[nm][:20]:
            g=make_guard({'cfg':{'ev_alpha':alpha,'confirm':conf,'xi_margin':marg}})
            sds=[]; orig=g.step
            def st(t,q,dq,quat,gyro,tau=None,q_cmd=None,orig=orig,g=g,sds=sds):
                o=orig(t,q,dq,quat,gyro,tau,q_cmd)
                if 'sd' in g.feat: sds.append(g.feat['sd'])
                return o
            g.step=st
            r=run_episode(cond_of(it),push=(it['J']/it['dur'],it['dur'],math.radians(it['ang'])),body=it.get('body',0),guard=g,T_after=1.5)
            tf.append(r['t_fire']); mx.append(max(sds) if sds else -9)
        out.append((nm,sum(x is not None for x in tf),np.median([x for x in tf if x is not None]) if any(x is not None for x in tf) else None,round(max(mx),3) if nm=='D2' else ''))
    print('alpha',alpha,'confirm',conf,'margin',marg,out,flush=True)
