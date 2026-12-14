import sys; sys.path.insert(0,'../..')
import numpy as np
from fall_guard import FallGuard
for f,t0,t1 in (('002637',25.5,1e9),('001958',23.3,47.3),('001958',47.0,1e9)):
    z=np.load('../../../robot_logs/2026-12-11/getup_run_20261212_%s.npz'%f,allow_pickle=True)
    t=z['t']-z['t'][0]
    g=FallGuard(); fired=None; sds=[]
    for k in np.nonzero((t>=t0)&(t<t1))[0]:
        o=g.step(t[k],z['q'][k],z['dq'][k],z['quat'][k],z['gyro'][k])
        if g.feat.get('sd') is not None: sds.append(g.feat['sd'])
        if o is not None: fired=(t[k],g.reason); break
    print(f,t0,'fired',fired,'sd max',np.round(max(sds),3) if sds else None,'e0',g.e0, 'feat',{k:np.round(v,3) for k,v in g.feat.items()} if fired else '')
