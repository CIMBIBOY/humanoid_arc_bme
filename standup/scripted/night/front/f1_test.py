"""F1: 20 randomized prone resets (seed 101, H.conditions cal) settle face down; hand contact in the start pose reported."""
import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted'))
from hf_front import *
import json
rows=[]
for k,(c,yaw) in enumerate(conds(101,20)):
    sim=start(c,yaw); mon=H.Monitor(sim,np.ones(29))
    for i in range(50): H.step_mon(sim,sim.tgt,np.ones(29),np.ones(29),mon)       # 1 more second held, monitor on
    s=mon.summary(); g=sim.grav_b()
    rows.append(dict(k=k,z=sim.pelvis_z(),gx=float(g[0]),tilt=sim.tilt_deg(),t_floor=s['t_floor'],t_self=s['t_self'],clear=s['min_clear'],vmax=float(np.abs(sim.dq()).max())))
    print(k,'z %.3f gx %.3f tilt %.1f vmax %.3f  t_floor %.2f t_self %.2f clear %.3f'%(rows[-1]['z'],rows[-1]['gx'],rows[-1]['tilt'],rows[-1]['vmax'],s['t_floor'],s['t_self'],s['min_clear']))
print('face down (gx>0.9):',sum(r['gx']>0.9 for r in rows),'/20  z range %.3f-%.3f'%(min(r['z'] for r in rows),max(r['z'] for r in rows)),
      ' settled (vmax<0.05):',sum(r['vmax']<0.05 for r in rows),' start hand-floor contact in',sum(r['t_floor']>0 for r in rows),'/20, hand-self',sum(r['t_self']>0 for r in rows),'/20')
