"""Statically balanced rise path: for each fraction s of the rise, knee / ankle / waist / arms are interpolated between a
squat and SONIC's default pose, and the hip pitch is solved (bisection) so that the whole-body COM is X_TARGET ahead of
the ankle with both feet flat. Prints the path (used as RISE keyframes in stages.py)."""
import json, sys
import numpy as np, mujoco
from gsim import Sim, place_on_feet, DEFAULT
from traj import sym_pose, to_vars

def com_x(sim, q):
    m, d = sim.m, sim.d
    place_on_feet(m, d, sim.qadr, q)
    return d.subtree_com[1][0] - d.xpos[m.body("left_ankle_roll_link").id][0], d.qpos[2]

def solve(sim, v, xt):
    lo, hi = -2.5, 0.3
    for _ in range(40):
        mid = 0.5 * (lo + hi); v2 = v.copy(); v2[0] = mid
        x, _ = com_x(sim, sym_pose(v2))
        # more hip flexion (more negative) -> torso forward -> COM forward
        if x > xt: lo = mid
        else: hi = mid
    v2 = v.copy(); v2[0] = 0.5 * (lo + hi)
    return v2, com_x(sim, sym_pose(v2))

if __name__ == "__main__":
    sim = Sim()
    sq = np.array(json.loads(sys.argv[1])) if len(sys.argv) > 1 else np.array([-2.0, 0.2, 2.6, -0.8, 0.2, -1.2, 0.25, 1.0, 0.0])
    xt = float(sys.argv[2]) if len(sys.argv) > 2 else 0.04
    xt0 = float(sys.argv[3]) if len(sys.argv) > 3 else xt   # COM target at the squat end (s=0), linear to xt at s=1
    de = to_vars(DEFAULT)
    path = []
    for s in np.linspace(0, 1, 9):
        v = (1 - s) * sq + s * de
        v2, (x, z) = solve(sim, v, (1 - s) * xt0 + s * xt)
        path.append([round(float(a), 3) for a in v2])
        print(f"s {s:.3f} hip {v2[0]:+.3f} knee {v2[2]:.3f} ankle {v2[3]:+.3f} com_x {x:+.3f} pelvis_z {z:.3f}")
    print(json.dumps(path))
