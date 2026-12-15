import sys; sys.path.insert(0,'.'); sys.path.insert(0,'../..')
import numpy as np, json
from balance import quat_to_rot
for f in ('002637','001958'):
    z=np.load('../../../robot_logs/2026-12-11/getup_run_20261212_%s.npz'%f,allow_pickle=True)
    t=z['t']-z['t'][0]; ph=z['phase']; m=json.loads(str(z['meta']))
    print(f, m.get('phase_names'), 'tend',t[-1])
    tl=np.degrees(np.arccos([quat_to_rot(q)[2,2] for q in z['quat']]))
    for k in range(0,len(t),50):
        if t[k]>20: print('  t%.1f phase %s tilt %.1f height %.2f gyro %.2f kp0 %.0f'%(t[k],ph[k],tl[k],z['height'][k],np.abs(z['gyro'][k]).max(),z['kp_cmd'][k][0]))
