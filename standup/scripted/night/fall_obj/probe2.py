import os,sys
os.environ.setdefault("GR00T_WBC_DIR","/home/satiadmin/isaacsim/GR00T-WholeBodyControl"); os.environ["GSIM_SELFCOL"]="1"
sys.path.insert(0,'../..'); sys.path.insert(0,'../trip')
import numpy as np, mujoco, gsim
import loop as L
from scipy.optimize import least_squares
plan=L.load_plan(L.get_args(["--reflex","none"]).back)
sim=gsim.Sim({"self_collision":True}); m,d=sim.m,sim.d
q=np.array(plan["q_ref"][-1]).copy()
gsim.place_on_feet(m,d,sim.qadr,q)
pal=m.body("right_wrist_yaw_link").id
lo=sim.lo[22:29]; hi=sim.hi[22:29]
tp=np.array([0.30,-0.10,0.10])
def fk(a):
    q2=q.copy(); q2[22:29]=a; d.qpos[sim.qadr]=q2; mujoco.mj_kinematics(m,d)
    R=d.xmat[1].reshape(3,3); Rp=R.T@d.xmat[pal].reshape(3,3); pp=R.T@(d.xpos[pal]+d.xmat[pal].reshape(3,3)@[0.095,0,0]-d.xpos[1])
    return Rp,pp
def res(a,sgn):
    Rp,pp=fk(a)
    T=np.diag([1,sgn,sgn])
    return np.r_[(Rp-T).ravel()*1.0,(pp-tp)*5,0.05*(a-np.array([-0.5,-0.2,0,1.4,0,0,0]))]
for sgn in (1,-1):
    r=least_squares(res,np.array([-0.5,-0.2,0,1.4,0,0,0]),args=(sgn,),bounds=(lo,hi))
    Rp,pp=fk(r.x); print(sgn,r.x.round(3),pp.round(3),np.abs(Rp-np.diag([1,sgn,sgn])).max().round(3), r.cost)
print('---')
for a in ([0]*7,[0.2,-0.2,0,0.6,0,0,0],[-0.5,-0.2,0,1.4,0,0,0],[-1.5,-0.2,0,0,0,0,0],[0,0,0,1.5,0,0,0]):
    Rp,pp=fk(np.array(a,float)); print(a,pp.round(3),Rp[:,0].round(2),Rp[:,2].round(2), 'pelvis tilt R', d.xmat[1].reshape(3,3)[:,0].round(2))
