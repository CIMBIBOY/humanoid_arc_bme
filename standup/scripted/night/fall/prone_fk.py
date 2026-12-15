import sys; sys.path.insert(0,'.')
from fg_sim import *
import itertools
sim=Sim({'self_collision':True}); m,d=sim.m,sim.d
mon=H.Monitor(sim)
# body vertex sets
def verts(bodyfilter):
    V=[]
    for g in range(m.ngeom):
        if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH and bodyfilter(m.body(m.geom_bodyid[g]).name):
            me=m.geom_dataid[g]; v=m.mesh_vert[m.mesh_vertadr[me]:m.mesh_vertadr[me]+m.mesh_vertnum[me]][::4]
            V.append((g,v))
    return V
Vh=verts(lambda n:any(k in n for k in H.HAND_BODY_KEYS))
Vt=verts(lambda n:n in('torso_link','pelvis','left_shoulder_pitch_link','left_shoulder_roll_link','left_shoulder_yaw_link','left_elbow_link','right_elbow_link'))
Vte=verts(lambda n:n in('left_elbow_link',))
Vall=verts(lambda n:True)
Rp=np.array([[0,0,1],[0,1,0],[-1,0,0]],float)  # pelvis x -> -z  (prone), R_y(90)
q4=np.zeros(4); mujoco.mju_mat2Quat(q4,Rp.flatten())
def zs(V):
    out=[]
    for g,v in V: out.append(d.geom_xpos[g][2]+v@d.geom_xmat[g].reshape(3,3)[2])
    return np.concatenate(out)
res=[]
for sp,sr,sy,el in itertools.product(np.arange(-3,0.6,0.5),np.arange(0,1.7,0.4),np.arange(-1.8,1.9,0.6),np.arange(-1,2.1,0.5)):
    q=np.zeros(29); q[15]=sp;q[16]=sr;q[17]=sy;q[18]=el; q[22]=sp;q[23]=-sr;q[24]=-sy;q[25]=el
    d.qpos[:]=0; d.qpos[3:7]=q4; d.qpos[sim.qadr]=q; mujoco.mj_kinematics(m,d)
    floor=zs(Vt).min() if False else min(zs([v for v in Vall if m.body(m.geom_bodyid[v[0]]).name in ('torso_link','pelvis')]).min(), zs(Vte).min()-0.0)
    hz=zs(Vh).min()-floor
    ez=zs(Vte).min()-floor
    res.append((hz,ez,sp,sr,sy,el))
res.sort(reverse=True)
for r in res[:15]: print(np.round(r,2))
print('with elbow low (<0.06):')
for r in [r for r in res if r[1]<0.06][:10]: print(np.round(r,2))
