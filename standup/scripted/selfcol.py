"""Self-collision check of a trajectory's planned poses (kinematic; the dynamic MuJoCo model has robot-robot contacts
off, as policy/mj_sim.py). Reports pairs of non-adjacent robot bodies whose mesh hulls overlap by more than --depth.
python selfcol.py traj/x.npz [--depth 0.01] [--every 5]"""
import argparse, json
import numpy as np, mujoco
from gsim import build_model, JOINTS

ap = argparse.ArgumentParser(); ap.add_argument("traj"); ap.add_argument("--depth", type=float, default=0.01)
ap.add_argument("--every", type=int, default=5); ap.add_argument("--measured", action="store_true")
a = ap.parse_args()
m = build_model(self_collision=True); d = mujoco.MjData(m)
qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in JOINTS])
z = np.load(a.traj); Q = z["q_ref"]
def adjacent(b1, b2):
    return m.body_parentid[b1] == b2 or m.body_parentid[b2] == b1 or m.body_parentid[m.body_parentid[b1]] == b2 or m.body_parentid[m.body_parentid[b2]] == b1
hits = {}
for i in range(0, len(Q), a.every):
    d.qpos[:] = 0; d.qpos[3] = 1; d.qpos[2] = 2.0; d.qpos[qadr] = Q[i]
    mujoco.mj_forward(m, d)
    for k in range(d.ncon):
        c = d.contact[k]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if b1 == 0 or b2 == 0 or adjacent(b1, b2) or c.dist > -a.depth:
            continue
        if "hand" in m.body(b1).name and "hand" in m.body(b2).name:
            continue
        key = tuple(sorted((m.body(b1).name, m.body(b2).name)))
        h = hits.setdefault(key, [i * 0.02, i * 0.02, 0.0]); h[1] = i * 0.02; h[2] = max(h[2], -c.dist)
for k, (t0, t1, dep) in sorted(hits.items(), key=lambda kv: kv[1][0]):
    print(f"{k[0]} x {k[1]}: t {t0:.1f}-{t1:.1f} s, max overlap {dep*100:.1f} cm")
print(json.dumps({"pairs": len(hits)}))
