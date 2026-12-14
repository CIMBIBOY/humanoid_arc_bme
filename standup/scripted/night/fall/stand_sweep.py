import sys; sys.path.insert(0,'.')
from fg_sim import *
import itertools
c=make_cond(H.conditions(101,40,cal=True)[0][0]); rig=Rig(c)
m,d,sim=rig.sim.m,rig.sim.d,rig.sim
q0=rig.tr['q_ref'][-1].copy()
def side_of(n): return 'left' if n.startswith('left') else 'right' if n.startswith('right') else ''
hand_g={}
for g in range(m.ngeom):
    n=m.body(m.geom_bodyid[g]).name
    if m.geom_contype[g] and any(k in n for k in HAND_KEYS_ALL) if False else False: pass
import fg_sim
keys=fg_sim.HAND_KEYS
hg=[g for g in range(m.ngeom) if m.geom_contype[g] and any(k in m.body(m.geom_bodyid[g]).name for k in keys)]
og=[g for g in range(m.ngeom) if m.geom_contype[g] and not any(k in m.body(m.geom_bodyid[g]).name for k in keys) and m.geom_bodyid[g]!=0]
arm_names=('shoulder','elbow','wrist')
fd=np.zeros(6)
def clear(q):
    d.qpos[sim.qadr]=q; mujoco.mj_kinematics(m,d); mujoco.mj_comPos(m,d); mujoco.mj_collision(m,d)
    best=(9,None)
    for a in hg:
        ba=m.body(m.geom_bodyid[a]).name
        for b in og:
            bb=m.body(m.geom_bodyid[b]).name
            if any(k in bb for k in arm_names) and side_of(bb)==side_of(ba): continue
            dd=mujoco.mj_geomDistance(m,d,a,b,0.3,fd)
            if dd<best[0]: best=(dd,(ba,bb))
    return best
res=[]
for sp,sr,el,wr in itertools.product((0.2,0.0,-0.2,-0.4),(0.2,0.35,0.5),(0.6,0.9,1.2),(0.0,1.6,-1.6)):
    q=q0.copy(); q[15],q[16],q[18],q[19]=sp,sr,el,wr; q[22],q[23],q[25],q[26]=sp,-sr,el,-wr
    b=clear(q); res.append((round(b[0],3),sp,sr,el,wr,b[1]))
print('current',clear(q0))
res.sort(key=lambda x:-x[0])
for r in res[:14]: print(r)
