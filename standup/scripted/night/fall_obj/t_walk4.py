import os,sys
sys.path.insert(0,'.')
import objlib as O, numpy as np, math
import mix_h as MH, mix_h3 as M3
MH.ARGS.floor='fric'
O.WALK[0]=1; O.MIX[0]=[("walk_none",1.0)]; O.OBJ[0]=1; O.WALK_STEPS=(2,3)
idx=int(sys.argv[1])
it=O.build_item_obj(711,idx,40); ep,kind,snap,plan=it; sim=ep.sim
ev,prog=ep.make_event('walk_none'); st=ep.stand
print(ev)
R0=sim.R(); yaw=math.atan2(R0[1,0],R0[0,0]); c,s=math.cos(yaw),math.sin(yaw)
def hf(v): return np.array([c*v[0]+s*v[1], -s*v[0]+c*v[1]])
for i in range(260):
    t=float(sim.d.time); q,dq,quat,gyro=ep.meas(); cmd=st.step_cmd(t,q,dq,quat,gyro); ep.world.tick(cmd['q'],cmd['kp'],cmd['kd'])
    ts=t-st.step_t0
    if i%5==0:
        lf=hf(sim.d.xpos[sim.b_foot['left']]); rf=hf(sim.d.xpos[sim.b_foot['right']]); pl=hf(sim.d.xpos[1]); com=hf(sim.d.subtree_com[1])
        lean=sim.R()[:,2]; lh=hf(lean)
        print(round(ts,2),'seg',prog._loc(ts)[0].side,round(prog._loc(ts)[1],2),'tilt',round(sim.tilt_deg(),1),'lean',lh.round(3),'zL/R',round(sim.d.xpos[sim.b_foot['left']][2],3),round(sim.d.xpos[sim.b_foot['right']][2],3),'L',lf.round(3),'R',rf.round(3),'com',com.round(3))
    if sim.tilt_deg()>30: break
