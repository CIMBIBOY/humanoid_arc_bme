import os,sys
os.environ.setdefault("GR00T_WBC_DIR","/home/satiadmin/isaacsim/GR00T-WholeBodyControl"); os.environ["GSIM_SELFCOL"]="1"
sys.path.insert(0,'../..'); sys.path.insert(0,'../trip')
import numpy as np, mujoco, gsim
import loop as L
plan=L.load_plan(L.get_args(["--reflex","none"]).back)
sim=gsim.Sim({"self_collision":True}); m,d=sim.m,sim.d
q=np.array(plan["q_ref"][-1]).copy(); print(q[15:29])
for sp,sr,el in [(-0.5,-0.15,1.4),(-0.7,-0.2,1.6),(-0.4,-0.1,1.2),(-0.8,-0.15,1.3)]:
    q2=q.copy(); q2[22:29]=[sp,sr,0,el,0,0,0]
    gsim.place_on_feet(m,d,sim.qadr,q2); mujoco.mj_forward(m,d)
    pal=m.body("right_wrist_yaw_link").id
    R=d.xmat[1].reshape(3,3)
    pp=R.T@(d.xpos[pal]-d.xpos[1]); print((sp,sr,el),'palm in pelvis',pp.round(3),'palm axes in pelvis\n',(R.T@d.xmat[pal].reshape(3,3)).round(2))
# palm geom extents in palm frame
pal=m.body("right_wrist_yaw_link").id
for g in range(m.ngeom):
    if m.geom_bodyid[g]==pal:
        me=m.geom_dataid[g]; v=m.mesh_vert[m.mesh_vertadr[me]:m.mesh_vertadr[me]+m.mesh_vertnum[me]]
        print('palm geom',g,v.min(0).round(3),v.max(0).round(3), m.geom_pos[g], m.geom_quat[g])
# torso extent
print('pelvis z', d.xpos[1])
