import sys, json
import numpy as np, mujoco
from gsim import Sim, place_on_feet
from traj import sym_pose
sim = Sim(); m, d = sim.m, sim.d
fb = m.body("left_ankle_roll_link").id
hands = [m.body(n).id for n in ("left_wrist_yaw_link", "right_wrist_yaw_link")]
def info(v):
    place_on_feet(m, d, sim.qadr, sym_pose(v)); mujoco.mj_forward(m, d)
    R = d.xmat[1].reshape(3, 3)
    h = R[:, 0][:2] / np.linalg.norm(R[:, 0][:2]) if np.linalg.norm(R[:, 0][:2]) > 1e-3 else np.array([1, 0])
    zmin = min(d.geom_xpos[g][2] - (m.geom_size[g][0] if m.geom_type[g] == 2 else 0) for g in range(m.ngeom) if m.geom_bodyid[g] in hands)
    ankle_x = d.xpos[fb][:2] @ h
    return dict(z=round(float(d.qpos[2]), 3), tilt=round(float(np.degrees(np.arccos(R[2, 2]))), 1),
                com_ankle=round(float(d.subtree_com[1][:2] @ h - ankle_x), 3), hand_z=round(float(zmin), 3),
                hand_x=round(float(d.xpos[hands[0]][:2] @ h - ankle_x), 3))
if __name__ == "__main__":
    for a in sys.argv[1:]:
        print(a, info(json.loads(a)))
