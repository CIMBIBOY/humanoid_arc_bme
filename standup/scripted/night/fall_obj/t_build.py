import os,sys
sys.path.insert(0,'.')
import objlib as O, numpy as np, mujoco, time
t=time.time()
it=O.build_item_obj(501,0,250)
print('built',it is not None, round(time.time()-t,1))
ep,kind,snap,plan=it
print(kind, O.obj_state(ep.sim), ep.sim.pelvis_z(), ep.sim.tilt_deg(), ep.sim.d.ncon)
print('mass', ep.sim.m.body_subtreemass[1], 'eq', ep.sim.d.eq_active)
print(np.isnan(ep.sim.d.qpos).any())
