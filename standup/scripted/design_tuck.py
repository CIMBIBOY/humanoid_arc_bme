"""Seated tuck path: poses with both feet flat on the floor AND the pelvis just touching it (clearance CLR), from knees
bent K0 to the deep squat S* (COM over the feet). For each knee angle the hip pitch is solved by bisection.
Prints com_x relative to the ankle and to the lowest pelvis point (both must stay > 0 to not tip back)."""
import json, sys
import numpy as np, mujoco
from gsim import Sim, place_on_feet
from traj import sym_pose
sim = Sim(); m, d = sim.m, sim.d
low = [m.body(n).id for n in ["pelvis", "left_hip_pitch_link", "right_hip_pitch_link", "left_hip_roll_link", "right_hip_roll_link", "left_hip_yaw_link", "right_hip_yaw_link"]]
geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in low and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
fb = m.body("left_ankle_roll_link").id
def seat(q):
    place_on_feet(m, d, sim.qadr, q)
    zmin, xlow = 9, 0
    for g in geoms:
        mid = m.geom_dataid[g]; a = m.mesh_vertadr[mid]; n = m.mesh_vertnum[mid]
        v = m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        k = np.argmin(v[:, 2])
        if v[k, 2] < zmin: zmin, xlow = v[k, 2], v[k, 0]
    ax = d.xpos[fb][0]
    return zmin, d.subtree_com[1][0] - ax, xlow - ax
CLR = float(sys.argv[1]) if len(sys.argv) > 1 else 0.01
END = np.array([-2.5, 0.3, 2.8, -0.7, 0.24, -1.5, 0.25, 1.4, 0.0])
START = np.array([-2.2, 0.0, 1.2, -0.3, 0.24, -0.8, 0.25, 1.2, 0.0])
path = []
for s in np.linspace(0, 1, 7):
    v = (1 - s) * START + s * END
    lo, hi = -2.5, -0.5   # more flexion lowers the pelvis? bisection on clearance
    for _ in range(40):
        mid = 0.5 * (lo + hi); v[0] = mid; z, _, _ = seat(sym_pose(v))
        if z > CLR: lo = mid   # too high: less hip flexion (toward hi)
        else: hi = mid
    v[0] = 0.5 * (lo + hi); z, cx, px = seat(sym_pose(v))
    path.append([round(float(x), 3) for x in v])
    print(f"s {s:.2f} hip {v[0]:+.3f} knee {v[2]:.2f} ankle {v[3]:+.2f} clearance {z:+.3f} com-ankle {cx:+.3f} pelvis_low-ankle {px:+.3f} com-pelvis_low {cx-px:+.3f}")
print(json.dumps(path))
