import os,sys,time
sys.path.insert(0,'.')
import objlib as O, numpy as np, mujoco
import mix_h3 as M3, loop as L, mix_h as MH
MH.ARGS.floor='fric'
O.WALK[0]=1; O.MIX[0]=[("walk_none",1.0)]; O.OBJ[0]=1 if 'obj' in sys.argv else 0
if 'arc' in sys.argv: O.WALK_ARC[0]=1
O.WALK_STEPS=(2,3)
it=O.build_item_obj(701,0,14); ep,kind,snap,plan=it
sim=ep.sim
ev,prog=ep.make_event('walk_none'); st=ep.stand
print({k:v for k,v in ev.items()}, 'Tsh',prog.Tsh,prog.Tsw,prog.Tdb,'ky',prog.ky)
t0=float(sim.d.time)
for i in range(260):
    t=float(sim.d.time); q,dq,quat,gyro=ep.meas(); cmd=st.step_cmd(t,q,dq,quat,gyro); ep.world.tick(cmd['q'],cmd['kp'],cmd['kd'])
    if i%4==0:
        lf=sim.d.xpos[sim.b_foot['left']]; rf=sim.d.xpos[sim.b_foot['right']]; pl=sim.d.xpos[1]
        ts=t-st.step_t0
        print(round(ts,2),O.obj_state(sim) if O.OBJ[0] else '','tilt',round(sim.tilt_deg(),1),'z',round(sim.pelvis_z(),3),'lf',lf.round(3),'rf',rf.round(3),'pel',pl[:2].round(3), 'seg',prog._loc(ts)[0].side, round(prog._loc(ts)[1],2))
    if sim.tilt_deg()>25: break
