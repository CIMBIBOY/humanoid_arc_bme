"""Round 3: copy of getup_candA9.npz with the standing arm posture 0.2, +-0.65, 0.6 (shoulder roll abducted) for the trip loop (loop.py --back PATH).
The shoulder roll is ramped from its plan value to 0.65 over the last 130 rows (a ramp during the stand phase, arms are clear of the legs there), com_b of those rows is
shifted by the MuJoCo COM change of the pose (as mix_h.build_item does for FG_STAND_ARM). The plan file in traj/ is not touched."""
import sys, os
os.environ.setdefault("GR00T_WBC_DIR", "/home/satiadmin/isaacsim/GR00T-WholeBodyControl")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import numpy as np, mujoco
import gsim
src = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'traj', 'getup_candA9.npz'))
dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'getup_candA9_abd.npz')
z = dict(np.load(src, allow_pickle=True))
q = z['q_ref'].copy(); cb = z['com_b'].copy()
sim = gsim.Sim({"self_collision": True}); m, d = sim.m, sim.d
def comp(qq):
    d.qpos[sim.qadr] = qq; mujoco.mj_kinematics(m, d)
    ms = m.body_mass; c = (ms[:, None] * d.xipos).sum(0) / ms.sum()
    return d.xmat[sim.pelvis].reshape(3, 3).T @ (c - d.xpos[sim.pelvis])
N, SR = 130, 0.65
n = len(q)
for k in range(n - N, n):
    a = min(1.0, (k - (n - N)) / (N * 0.4))                  # ramp over the first 40 % of the rows, then hold
    q0 = q[k].copy()
    q[k, 16] = (1 - a) * q0[16] + a * SR; q[k, 23] = (1 - a) * q0[23] - a * SR
    cb[k] = cb[k] + comp(q[k]) - comp(q0)
z['q_ref'] = q; z['com_b'] = cb
np.savez(dst, **z)
print('wrote', dst, 'last row arms', np.round(q[-1, 15:29], 2), 'com_b shift', np.round(cb[-1] - np.load(src, allow_pickle=True)['com_b'][-1], 4))
