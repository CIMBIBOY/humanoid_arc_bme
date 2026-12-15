import sys; sys.path.insert(0,'.')
import numpy as np, mujoco, time
import hf_lib as H
from gsim import Sim, KP0, KD0, EFF, place_on_feet, JOINTS
from player_core import load_traj, Player
tr=load_traj('traj/getup_v9.npz')
print(tr['T'], tr['t_end'], tr['phase_names'])
q=tr['q_ref'][-1]; print(np.round(q,2)); print('kp',tr['kp'][-1].round(0)); print('kd',tr['kd'][-1].round(1))
print({k:tr[k] for k in ('kx','kv','ky','kvy','max_shift','hip_k') if k in tr})
c=H.conditions(101,40,cal=True)[0][0]
sim=Sim(c['rand']); m,d=sim.m,sim.d
mujoco.mj_resetData(m,d)
place_on_feet(m,d,sim.qadr,q)
d.qpos[2]+=0.002
mujoco.mj_forward(m,d)
pl=Player(tr); pl.start(sim.q(),-100.0)
mon=H.Monitor(sim,np.ones(29))
t0=time.time()
for i in range(300):
    t=i*0.02
    cmd=pl.step(t,sim.q(),sim.dq(),d.qpos[3:7].copy(),sim.gyro())
    H.step_mon(sim,cmd['q'],cmd['kp']/KP0,cmd['kd']/KD0,mon)
    if i%50==0: print(i,sim.pelvis_z(),sim.tilt_deg(),cmd['done'])
print(time.time()-t0, mon.summary())
