import sys; _A3=list(sys.argv)
exec(open('/media/satiadmin/data0/claude-tmp/claude-1000/s/271752353446/scratchpad/kneelpkg/rollfix.py').read().rsplit("def run_g",1)[0])
p='/media/satiadmin/data0/claude-tmp/claude-1000/s/271752353446/scratchpad/kneelpkg/getup_candA7.npz'
cs=H.conditions(7,20,cal=True); tr=load_traj(p)
for ci in range(20):
    cond,yaw=cs[ci]; r=dict(cond['rand'] or {}); sim=Sim(r); sim.m.body_ipos[sim.torso,1]+=0.015; mujoco.mj_setConst(sim.m,sim.d)
    rng=np.random.default_rng(cond['seed']); sim.reset_lying(rng,joint_noise=cond['noise'],yaw=yaw)
    pl=make_player(3.0,0.4)(tr); pl.start(sim.q(),0.0); mon=H.Monitor(sim,np.ones(29)); hit=None; trace=[]
    for i in range(tr['T']+100):
        t=i*0.02; cmd=pl.step(t,sim.q(),sim.dq(),sim.d.qpos[3:7].copy(),sim.gyro()); H.step_mon(sim,cmd['q'],cmd['kp']/KP0,cmd['kd']/KD0,mon)
        w,x,y,z=sim.d.qpos[3:7]; ro=np.degrees(np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)))
        if i%10==0 and 8<t<14: trace.append(f"{t:.1f}:{ro:+.0f}/{sim.pelvis_z():.2f}/b{tr['bal'][min(i,tr['T']-1)]:.0f}")
        if hit is None and abs(ro)>25 and sim.pelvis_z()>0.1 and t>3: hit=(round(t,2),min(i,tr['T']-1),float(tr['bal'][min(i,tr['T']-1)]),round(sim.pelvis_z(),2))
    if hit: print(ci,'side at',hit,' '.join(trace[::2]))
