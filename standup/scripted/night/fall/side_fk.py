import sys; sys.path.insert(0,'.')
from fg_sim import *
import itertools
sim=Sim({'self_collision':True}); m,d=sim.m,sim.d
def verts(bodyfilter,sub=4):
    V=[]
    for g in range(m.ngeom):
        if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH and bodyfilter(m.body(m.geom_bodyid[g]).name):
            me=m.geom_dataid[g]; v=m.mesh_vert[m.mesh_vertadr[me]:m.mesh_vertadr[me]+m.mesh_vertnum[me]][::sub]; V.append((g,v))
    return V
Vh=verts(lambda n:'left' in n and any(k in n for k in H.HAND_BODY_KEYS))
Vfl=verts(lambda n:n in('torso_link','pelvis','left_shoulder_pitch_link','left_shoulder_roll_link','left_shoulder_yaw_link','left_elbow_link','left_wrist_roll_link'))
Vte=verts(lambda n:n in('left_elbow_link',))
Rm=np.array([[1,0,0],[0,0,1],[0,-1,0]],float)   # R_x(-90): y -> -z (left side down)
q4=np.zeros(4); mujoco.mju_mat2Quat(q4,Rm.flatten())
def zs(V): return np.concatenate([d.geom_xpos[g][2]+v@d.geom_xmat[g].reshape(3,3)[2] for g,v in V])
res=[]
for sp,sr,sy,el in itertools.product(np.arange(-3,0.6,0.5),np.arange(0,1.7,0.4),np.arange(-1.8,1.9,0.6),np.arange(-1,2.1,0.5)):
    q=np.zeros(29); q[15]=sp;q[16]=sr;q[17]=sy;q[18]=el
    d.qpos[:]=0; d.qpos[3:7]=q4; d.qpos[sim.qadr]=q; mujoco.mj_kinematics(m,d)
    fl=zs(Vfl).min(); hz=zs(Vh).min()-fl
    res.append((hz,zs(Vte).min()-fl,sp,sr,sy,el))
res.sort(reverse=True)
print('lower (left) arm, left side down: hand clearance, elbow z, sp sr sy el')
for r in res[:8]: print(np.round(r,2))
print('with elbow low (<0.1):')
for r in [r for r in res if r[1]<0.1][:8]: print(np.round(r,2))
