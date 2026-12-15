"""getup_back_i2v = i2t + ARM-ONLY edit over the squat lift (plan rows 410..600): shoulder roll OUTWARD (+0.20 rad, left +, right -) and shoulder pitch FORWARD (-0.25 rad both)
so the upper arm/elbow stays clear of the knee/thigh path (the real stall pushed the arm forward by 0.24 and outward by 0.15).  Min-jerk ramps 0.6 s in (8.2-8.8 s) and 0.8 s out (11.2-12.0 s).
Legs, waist, gains, timing, balance keys: bit-identical to i2t."""
import numpy as np, hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent; TRAJ = HERE.parents[1] / "traj"
mj = lambda x: (lambda x: 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5)(np.clip(x, 0, 1))
src = np.load(TRAJ / "getup_back_i2t.npz", allow_pickle=True); d = {k: src[k] for k in src.files}
q = d["q_ref"].astype(float).copy(); t = np.arange(len(q)) * float(d["dt"])
w = mj((t - 8.2) / 0.6) * (1 - mj((t - 11.2) / 0.8))
q[:, 16] += 0.20 * w; q[:, 23] -= 0.20 * w; q[:, 15] -= 0.25 * w; q[:, 22] -= 0.25 * w
d["q_ref"] = q.astype(src["q_ref"].dtype)
np.savez(TRAJ / "getup_back_i2v.npz", **d)
print("sha256", hashlib.sha256(open(TRAJ / "getup_back_i2v.npz", "rb").read()).hexdigest())
