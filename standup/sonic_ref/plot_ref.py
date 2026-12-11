"""Plot the reference clip: pelvis z, tilt, knees/hips (from the reference folder)."""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = sys.argv[1]; out = sys.argv[2]
bp = np.loadtxt(d + "/body_pos.csv", delimiter=",", skiprows=1); bq = np.loadtxt(d + "/body_quat.csv", delimiter=",", skiprows=1)
jp = np.loadtxt(d + "/joint_pos.csv", delimiter=",", skiprows=1)
t = np.arange(len(jp)) / 50
w, x, y, z = bq[:, 0], bq[:, 1], bq[:, 2], bq[:, 3]
upz = 1 - 2 * (x * x + y * y)
fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
ax[0].plot(t, bp[:, 2]); ax[0].set_ylabel("ref pelvis z (m)")
ax[1].plot(t, np.degrees(np.arccos(np.clip(upz, -1, 1)))); ax[1].set_ylabel("ref pelvis tilt (deg)")
for i, n in [(0, "L hip pitch"), (9, "L knee"), (13, "L ankle pitch"), (11, "L shoulder pitch"), (21, "L elbow")]:
    ax[2].plot(t, jp[:, i], label=n)
ax[2].legend(fontsize=7); ax[2].set_ylabel("rad"); ax[2].set_xlabel("clip time (s)")
plt.tight_layout(); plt.savefig(out, dpi=80)
