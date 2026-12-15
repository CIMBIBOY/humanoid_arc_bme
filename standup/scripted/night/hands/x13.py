import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import kin, arm, bk, clr, numpy as np
from player_core import load_traj
tr=load_traj('traj/getup_back_v2.npz'); t2=arm.offset(tr,0,-0.3,2.0,2.2,2.9,3.2)
import tempfile, planedit as PE
PE.save(t2,'/tmp/_x13.npz') if False else None
cs,asym=bk.set_conditions('E0'); c,y=cs[0]
S={}
def probe(sim,t,cmd):
    for tt in (2.34,2.46,2.58):
        if abs(t-tt)<0.01: S[tt]=(sim.d.qpos.copy(),sim.q().copy(),sim.d.qvel.copy())
bk.rollout(t2,c,y,asym,keep=False,hold=0.1,probe=probe,t_max=2.7)
sim=bk.make_sim(c,y,asym)
for tt,(qp,q29,qv) in S.items():
    cl=clr.Clr(0.03,margin_s=0.01)
    d0=kin.clearance(sim,qp,q29,cl)
    (J,x),df,dsm=kin.solve(sim,qp,q29)
    print(tt,'static floor',round(d0[0],4),'solved dq',np.round(x,2),'floor',round(df,3),'armq',np.round(q29[15:21],2))
