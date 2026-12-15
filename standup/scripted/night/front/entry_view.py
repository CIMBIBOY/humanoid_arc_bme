import sys,json; sys.path.insert(0,'.'); sys.path.insert(0,'night/front')
from hf_front import *
import cma_tri as CT, static_gen as SG, tripod as TR
from pose_lab import contacts
import hf_front as HF
j=json.load(open(SG.OUT+sys.argv[1]+'.json')); x=np.array(j['x']); tr=CT.plan(x); c,yaw=conds(7,2)[0]
ks=CT.keys_from(x); print('key times',[round(k[0],1) for k in ks])
# step-wise replay with geometry prints
from player_core import Player
cond=dict(c); r=dict(cond['rand'] or {}); r['self_collision']=True; sim=Sim(r); rng=np.random.default_rng(cond['seed'])
sim.reset_prone(rng,joint_noise=cond['noise'],yaw=yaw); mon=H.Monitor(sim,H.eff_scale_from())
pl=Player(tr); pl.start(sim.q(),0.0)
for i in range(int(tr['t_end']/0.02)+50):
    t=i*0.02; cmd=pl.step(t,sim.q(),sim.dq(),sim.d.qpos[3:7].copy(),sim.gyro())
    if cmd['abort'] or cmd['done']: break
    H.step_mon(sim,cmd['q'],cmd['kp']/KP0,cmd['kd']/KD0,mon)
    if i%25==0 and t>=5.0: print('%.1f z%.2f'%(t,sim.pelvis_z()),[round(v,2) for v in TR.geom(sim)],{k.replace('floor:','').replace('_link',''):v for k,v in contacts(sim).items()})
