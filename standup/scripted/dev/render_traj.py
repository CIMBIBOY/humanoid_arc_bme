import numpy as np, sys
from gsim import Sim, KP0, KD0, Camera, render_sheet
from player_core import Player, load_traj
tr=load_traj(sys.argv[1]); t0=float(sys.argv[3]); t1=float(sys.argv[4]); dtf=float(sys.argv[5]) if len(sys.argv)>5 else 0.25
az=float(sys.argv[6]) if len(sys.argv)>6 else None
sim=Sim(); rng=np.random.default_rng(0); sim.reset_lying(rng, joint_noise=0, yaw=0.0)
pl=Player(tr); pl.start(sim.q(),0); cam=Camera(sim.m); shots=[]
for i in range(int(t1/0.02)+1):
    t=i*0.02; cmd=pl.step(t,sim.q(),sim.dq(),sim.d.qpos[3:7].copy(),sim.gyro()); sim.step(cmd["q"],gain=cmd["kp"]/KP0,dgain=cmd["kd"]/KD0)
    if t>=t0 and abs(t/dtf-round(t/dtf))<1e-6: shots.append((cam.shot(sim,az=az),f"t={t:.2f} z={sim.pelvis_z():.2f} {cmd['phase']}"))
render_sheet(shots,sys.argv[2])
