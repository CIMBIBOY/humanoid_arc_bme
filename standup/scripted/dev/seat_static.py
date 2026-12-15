import numpy as np, mujoco, itertools
from gsim import Sim, place_on_feet
from traj import sym_pose
sim=Sim(); m,d=sim.m,sim.d
pel=[g for g in range(m.ngeom) if m.geom_bodyid[g] in (1,) and m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH]
low_bodies=[m.body(n).id for n in ["pelvis","left_hip_pitch_link","right_hip_pitch_link","left_hip_roll_link","right_hip_roll_link","left_hip_yaw_link","right_hip_yaw_link"]]
geoms=[g for g in range(m.ngeom) if m.geom_bodyid[g] in low_bodies and m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH]
def minz(gs):
    z=9
    for g in gs:
        mid=m.geom_dataid[g]; a=m.mesh_vertadr[mid]; n=m.mesh_vertnum[mid]
        v=m.mesh_vert[a:a+n]@d.geom_xmat[g].reshape(3,3).T + d.geom_xpos[g]; z=min(z,v[:,2].min())
    return z
fb=m.body("left_ankle_roll_link").id
best=[]
for hip,knee,ank,roll,waist,sh in itertools.product([-2.5,-2.3,-2.1,-1.9],[2.2,2.5,2.8],[-0.85,-0.7,-0.5],[0.0,0.3,0.6],[0.24,0.45],[-1.5,-0.8]):
    q=sym_pose([hip,roll,knee,ank,waist,sh,0.25,1.4,0.0]); place_on_feet(m,d,sim.qadr,q)
    R=d.xmat[fb].reshape(3,3); ax=d.xpos[fb]
    comx=(d.subtree_com[1]-ax)[0]  # foot frame aligned with world x when level
    best.append((round(minz(geoms),3), round(comx,3), hip,knee,ank,roll,waist,sh))
best.sort(key=lambda r: r[0])
print("lowest seat clearance poses (clearance, com_x rel ankle [sole -0.05..0.12]):")
for r in best[:15]: print(r)
print("max com_x among clearance<0.04:", max([r for r in best if r[0]<0.04], key=lambda r:r[1]))
