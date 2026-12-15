import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import bk, numpy as np, mujoco
from player_core import load_traj
cs,asym=bk.set_conditions('E0'); sim=bk.make_sim(cs[0][0],cs[0][1],asym); m,d=sim.m,sim.d
tr=load_traj('traj/getup_back_v2.npz')
q=np.asarray(tr['q_ref'])[int(3.0/0.02)].copy()
print('arm masses', [round(m.body_subtreemass[m.body(n).id],2) for n in ('left_shoulder_pitch_link','left_elbow_link','left_wrist_roll_link')],'total',m.body_subtreemass[1])
def com(qq):
    d.qpos[:]=0; d.qpos[3]=1; d.qpos[sim.qadr]=qq; mujoco.mj_kinematics(m,d); mujoco.mj_comPos(m,d); mujoco.mj_com(m,d) if hasattr(mujoco,'mj_com') else None
    mujoco.mj_forward(m,d)
    c=d.subtree_com[1].copy(); return c-d.xpos[1]
c0=com(q); print('plan q3.0 arm',np.round(q[15:22],2),'com rel pelvis',np.round(c0,3))
for nm,a in (('hang',[0,0.2,0,0,0,0,0]),('fwd bent',[0.5,0.3,0,1.5,0,0,0]),('lateral',[0,1.5,0,0,0,0,0]),('up fwd',[1.5,0.3,0,0.5,0,0,0]),('plan',q[15:22])):
    q2=q.copy(); q2[15:22]=a; q2[22:29]=np.array(a)*np.array([1,-1,-1,1,-1,1,-1]); print(nm,np.round(com(q2)-c0,4))
