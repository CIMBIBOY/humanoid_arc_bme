"""getup_back_i2w = i2t with the waist-pitch swing during the squat lift removed (the real waist cannot follow it: tau saturates at 50 Nm,
trunk stays ~0.4 rad too far forward) and a hip-pitch compensation of the same angle.
  waist_new(row) = plan waist up to row W0 (470, plan 0.20), held at that value until row W1 (545), then min-jerk back to the plan at row W2 (620).
  delta = waist_new - waist_plan ;  hip_pitch (both) += SIGN * K * delta   (trunk pitch ~ hip + waist).
Nothing else changes (arms, knees, ankles, gains, balance keys, timing, row-indexed keys). Layout copy with the new sha is written too.
  python make_i2w.py [--name i2w] [--sign 1] [--k 1] [--w0 470 --w1 545 --w2 620]"""
import numpy as np, hashlib, argparse, re
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--name", default="i2w"); ap.add_argument("--sign", type=float, default=1.0); ap.add_argument("--k", type=float, default=1.0)
ap.add_argument("--w0", type=int, default=470); ap.add_argument("--w1", type=int, default=545); ap.add_argument("--w2", type=int, default=620)
a = ap.parse_args()
HERE = Path(__file__).resolve().parent; TRAJ = HERE.parents[1] / "traj"; RUN = HERE.parents[2] / "runner"
mj = lambda x: (lambda x: 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5)(np.clip(x, 0, 1))
src = np.load(TRAJ / "getup_back_i2t.npz", allow_pickle=True); d = {k: src[k] for k in src.files}
q = d["q_ref"].astype(float).copy(); n = len(q); r = np.arange(n)
hold = q[a.w0, 14]
wn = q[:, 14].copy()
hold_rows = (r >= a.w0) & (r < a.w1)
wn[hold_rows] = hold
b = (r >= a.w1) & (r <= a.w2)
s = mj((r[b] - a.w1) / (a.w2 - a.w1)); wn[b] = hold * (1 - s) + q[b, 14] * s
# smooth entry: blend plan -> hold over w0-15 .. w0 so there is no kink (plan is already ~hold at w0)
delta = wn - q[:, 14]; delta[r < a.w0] = 0.0
q[:, 14] = wn
for j in (0, 6): q[:, j] += a.sign * a.k * delta
d["q_ref"] = q.astype(src["q_ref"].dtype)
out = TRAJ / f"getup_back_{a.name}.npz"; np.savez(out, **d)
sha = hashlib.sha256(open(out, "rb").read()).hexdigest()
lay = (RUN / "layout_scripted_g1_back_i2t.yaml").read_text()
old = re.search(r"traj_sha256: (\w+)", lay).group(1)
lay = lay.replace(old, sha).replace("getup_back_i2t.npz", f"getup_back_{a.name}.npz")
lay += f"# {a.name} = i2t with waist pitch held at {hold:.2f} rad over rows {a.w0}-{a.w1} (min-jerk back to the plan by row {a.w2}) and hip pitch += {a.sign*a.k:+.1f} x (waist_new - waist_plan); final_back/make_i2w.py\n"
(RUN / f"layout_scripted_g1_back_{a.name}.yaml").write_text(lay)
print(a.name, "sha256", sha, "max delta", delta.max(), "hip row520", q[520, 0], "waist 520", wn[520])
