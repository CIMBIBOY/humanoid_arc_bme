import sys,json; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted')); sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from hf_front import *
import cma_roll as R, static_gen as SG
from make_traj import traj_dict
from gsim import PRONE_ANGLES
import hf_plan as HP
from player_core import Player
x=np.array(json.load(open(SG.OUT+sys.argv[1]))['x']); keys=R.keys_from(x)
tr=traj_dict([(t,q,g,'roll',False) for (t,q,g) in keys],HP.BAL,np.array(PRONE_ANGLES,float)); tr['tilt_lim']=np.full(tr['T'],180.0)
print('key times',[round(k[0],2) for k in keys])
c,yaw=conds(101,1)[0]
sim=start(c,yaw)
sim.m.body_ipos[sim.torso,1]+=0.015; mujoco.mj_setConst(sim.m,sim.d)

mon=H.Monitor(sim,H.eff_scale_from()); pl=Player(tr); pl.start(sim.q(),0.0)
m=sim.m; d=sim.d
hand_b=[i for i in range(m.nbody) if any(k in m.body(i).name for k in ('hand','wrist'))]
last=(0,0)
for i in range(int(tr['t_end']/0.02)+10):
    t=i*0.02; cmd=pl.step(t,sim.q(),sim.dq(),sim.d.qpos[3:7].copy(),sim.gyro())
    H.step_mon(sim,cmd['q'],cmd['kp']/KP0,cmd['kd']/KD0,mon)
    cur=(mon.t_floor,mon.t_self)
    if cur!=last:
        pairs=set()
        for k in range(d.ncon):
            cn=d.contact[k]; b1=m.geom_bodyid[cn.geom1]; b2=m.geom_bodyid[cn.geom2]
            if b1 in hand_b or b2 in hand_b: pairs.add((m.body(b1).name,m.body(b2).name))
        print('%.2f tf %.2f ts %.2f'%(t,*cur),sorted(pairs)[:4])
    last=cur
