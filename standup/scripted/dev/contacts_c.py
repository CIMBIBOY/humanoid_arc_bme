import numpy as np, mujoco, sys, importlib
from gsim import Sim, KP0, KD0
from player_core import Player, load_traj
tr=load_traj(sys.argv[1]); t_from=float(sys.argv[2]); t_to=float(sys.argv[3])
import json; cond=json.load(open(sys.argv[4]))["conds"][int(sys.argv[5])]; sim=Sim(cond["rand"]); rng=np.random.default_rng(cond["seed"]); sim.reset_lying(rng, joint_noise=cond["noise"], yaw=0.0)
pl=Player(tr); pl.start(sim.q(),0); m,d=sim.m,sim.d
c6=np.zeros(6)
for i in range(int(t_to/0.02)):
    t=i*0.02; cmd=pl.step(t,sim.q(),sim.dq(),d.qpos[3:7].copy(),sim.gyro()); sim.step(cmd["q"],gain=cmd["kp"]/KP0,dgain=cmd["kd"]/KD0)
    if t>=t_from and i%10==0:
        # heading = pelvis x projected
        R=sim.R(); h=R[:,0][:2]; h/=np.linalg.norm(h)
        per={}
        for k in range(d.ncon):
            c=d.contact[k]; b=m.geom_bodyid[c.geom1] if c.geom2==sim.floor_geom else m.geom_bodyid[c.geom2]
            mujoco.mj_contactForce(m,d,k,c6); nm=m.body(b).name.replace('_link','').replace('left_','L').replace('right_','R')
            x=float((d.contact[k].pos[:2]-d.qpos[:2])@h)
            f,xx=per.get(nm,(0,0)); per[nm]=(f+c6[0], x)
        com=float((d.subtree_com[1][:2]-d.qpos[:2])@h)
        print(f"t {t:.1f} z {sim.pelvis_z():.2f} com_x {com:+.2f} | "+" ".join(f"{k}:{v[0]:.0f}@{v[1]:+.2f}" for k,v in sorted(per.items(),key=lambda kv:-kv[1][0])[:6]))
