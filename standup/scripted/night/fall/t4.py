import sys; sys.path.insert(0,'.'); sys.path.insert(0,'../..')
import numpy as np, json
from balance import Balancer, quat_to_rot
from player_core import load_traj
tr=load_traj('../../traj/getup_v9.npz')
for f,t0 in (('002637',25.5),('001958',23.3)):
    z=np.load('../../../robot_logs/2026-12-11/getup_run_20261212_%s.npz'%f,allow_pickle=True)
    t=z['t']; print(f,t.shape,t[-1], z['q'].shape, list(z.keys()))
    t=t-t[0]; k=t>=t0
    print(json.loads(str(z['meta']))['phase_names'] if 'phase_names' in json.loads(str(z['meta'])) else '')
    b=Balancer(com_pelvis=tr['com_b'][-1],e_ref=tr['e_ref'][-1])
    E=np.array([b.error(q,qt)-tr['e_ref'][-1] for q,qt in zip(z['q'][k],z['quat'][k])])
    print(' n',k.sum(),'e mean',E.mean(0).round(3),'std',E.std(0).round(4),'min',E.min(0).round(3),'max',E.max(0).round(3))
    tl=np.degrees(np.arccos([quat_to_rot(q)[2,2] for q in z['quat'][k]])); print(' tilt',tl.mean().round(2),tl.max().round(2),'gyro max',np.abs(z['gyro'][k]).max(0).round(2))
    print(' dt',np.diff(t[k]).mean())
