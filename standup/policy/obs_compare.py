"""Compare Isaac's recorded policy observations (obs_dump.py) with mj_sim.py's builder on the same states."""
import sys
import numpy as np
import mj_sim
from standup import robot_params as P

d = np.load(sys.argv[1])
sim = mj_sim.Sim()
names = ["ang_vel*0.25", "gravity", "q-q0", "qd*0.05", "last_a"]
sizes = [3, 3, 29, 29, 29]
offs = np.cumsum([0] + [s * P.HISTORY for s in sizes])
err = {n: [] for n in names}
for i in range(1, len(d["obs"])):
    x, y, z, w = d["quat_xyzw"][i]
    sim.set_pose(d["pos"][i], [w, x, y, z], d["q"][i])
    R = sim.d.xmat[sim.pelvis].reshape(3, 3)
    sim.d.qvel[0:3] = d["lin_vel_w"][i]
    sim.d.qvel[3:6] = R.T @ d["ang_vel_w"][i]
    sim.d.qvel[sim.dadr] = d["qd"][i]
    sim.last_a = np.clip(d["act"][i - 1], -P.ACTION_CLIP, P.ACTION_CLIP)
    f = sim.frame()
    for k, n in enumerate(names):
        isaac_new = d["obs"][i][offs[k] + (P.HISTORY - 1) * sizes[k]: offs[k] + P.HISTORY * sizes[k]]
        err[n].append(np.abs(isaac_new - f[k]).max() / (np.abs(isaac_new).max() + 1e-6))
for n in names:
    e = np.array(err[n])
    print(f"{n:14s} rel max err: median {np.median(e):.2e}  max {e.max():.2e}")
# Isaac's own ang_vel_b vs R^T w
i = 100
x, y, z, w = d["quat_xyzw"][i]
sim.set_pose(d["pos"][i], [w, x, y, z], d["q"][i])
R = sim.d.xmat[sim.pelvis].reshape(3, 3)
print("ang_vel_b isaac", np.round(d["ang_vel_b"][i], 3), " R^T w_world", np.round(R.T @ d["ang_vel_w"][i], 3))
print("pelvis body pos mujoco vs isaac root", np.round(sim.d.xpos[sim.pelvis], 3), np.round(d["pos"][i], 3))
