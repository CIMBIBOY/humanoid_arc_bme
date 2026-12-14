"""build_front_f3.py : getup_front_f2 = slow SEGMENTAL roll prone -> supine over the RIGHT side (waist-yaw driven) + >=2 s supine hold + getup_back_i2 rows UNCHANGED.
Mechanism: right (bottom) arm goes overhead along the floor (on the roll axis, cannot prop), left arm = T outrigger; waist yaw -2.55 turns pelvis+legs to ~supine
(left knee push starts it, top leg thrown back), legs spread = base; waist unwinds -> torso rolls over the right shoulder; arms come down through the air.
  python build_front_f3.py [--force] [--out NAME]      numpy only. Joint order: L leg 0-5, R leg 6-11, waist y,r,p 12-14, L arm 15-21, R arm 22-28.
Elbow: 0 = forearm at 90 deg forward, +1.57 = straight (URDF)."""
import hashlib, os, re, sys
from pathlib import Path
import numpy as np
ST = Path("/home/satiadmin/isaacsim/wt_night_front/standup")
NAME = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "getup_front_f3"
SRC = ST / "scripted/traj/getup_front_i1.npz"; I2 = ST / "scripted/traj/getup_back_i2.npz"; OUT = ST / f"scripted/traj/{NAME}.npz"
LAY0 = ST / "runner/layout_scripted_g1_front_i1.yaml"; LAY = ST / f"runner/layout_scripted_g1_{NAME.replace('getup_', '')}.yaml"
sys.path.insert(0, str(ST / "scripted"))
B = dict(np.load(SRC, allow_pickle=True)); C = dict(np.load(I2, allow_pickle=True))
N0 = int((B["phase"] == 0).sum())
qS = C["q_ref"][0].copy()                                # i2 supine first row
assert np.array_equal(B["q_ref"][N0:], C["q_ref"]) and np.array_equal(B["kp"][N0:], C["kp"]) and np.array_equal(B["phase"][N0:], C["phase"] + 1)
V = os.environ.get("F2V", "b")   # a = the delivered, Isaac-tested plan; b = UNTESTED fix (F2V=b)
RT, RO = (-1.5, -0.1) if V == "a" else (-1.85, -0.5)   # right shoulder roll at T / overhead. b: the pitch axis is tilted 0.279 rad, so the arm is ON the pitch axis at
                                                        # roll -1.85 (pure spin, no cone sweep into the floor: variant a pressed the Dex3 with 243 N there) and straight overhead at -0.5
SC = float(os.environ.get("F2T", "1.0"))                 # time scale

def P(base, **kw):
    q = base.copy()
    for k, v in kw.items():
        q[int(k[1:])] = v
    return q
WB = float(os.environ.get("F3WB", "0.2"))                 # wrist pitch bias (rad): the floor holds the hands at about +0.15 (L) / -0.18 (R), a 0 command loads the wrists with 2-3 Nm
q0 = B["q_ref"][0].copy()
r0 = P(q0, j15=0.6, j16=0.45, j17=0, j18=1.2, j22=0.6, j23=-0.45, j24=0, j25=1.2, j20=WB, j27=-0.13)                 # prone, arms straight-ish, a little behind (off the floor)
K = []
k1 = P(r0, j15=0.1, j16=1.5, j18=1.5, j22=0.1, j23=RT, j25=1.5); K.append((3.0, k1))            # both arms to T along the floor
PS = float(os.environ.get("F3PS", "-2.7"))                                                      # right shoulder pitch of the spin / overhead (joint limit -3.089)
k2 = P(k1, j22=PS); K.append((5.0, k2))                                                        # right arm: spin about its own axis at T
k3 = P(k2, j23=RO, j27=-0.2); K.append((7.5, k3))                                                         # right arm sweeps overhead in the floor plane
k4 = P(k3, j27=-0.3, j12=-0.8, j0=-0.6, j1=0.5, j3=0.9); K.append((10.0, k4))                               # left knee pushes, waist starts turning the pelvis
k5 = P(k4, j12=-1.8, j0=0.4, j1=0.0, j3=0.6); K.append((13.0, k5))                                # pelvis on its right side: top leg thrown back
k6 = P(k5, j12=-2.55, j0=0.2, j1=0.3, j3=0.3, j7=-0.3); K.append((15.5, k6))                      # pelvis nearly supine
k7 = P(k6, j0=0.0, j1=0.4, j3=0.05, j7=-0.4); K.append((17.0, k7))                                # legs spread straight = base
k8 = P(k7, j12=0.0, j15=0.0, j16=0.25, j18=1.5); K.append((22.0, k8))                             # waist unwinds: torso rolls over the right shoulder; left arm to the side
k9 = P(k8, j22=0.0, j23=-0.25); K.append((26.0, k9))                                              # right arm comes down through the air above the chest
K.append((28.5, qS)); K.append((30.5, qS))                                                        # i2 start pose + 2 s still hold
XS = float(os.environ.get("F3SPIN", "2"))                  # extra seconds for the right arm spin (3 s -> 5 s keyframe) and everything after it
K = [((t + XS) if t > 3.0 else t, q) for (t, q) in K]
UW = float(os.environ.get("F3UW", "1.5"))                   # extra seconds for the waist unwind (k8: torso rolls over the right shoulder) and everything after it
K = [((t + UW) if t > 17.0 + XS + 1e-6 else t, q) for (t, q) in K]
dt = 0.02
rows = [r0[None]]; tp, qp = 0.0, r0
for (t, q) in K:
    n = int(round((t - tp) * SC / dt))
    s = (np.arange(1, n + 1) / n); s = 10 * s**3 - 15 * s**4 + 6 * s**5                           # min-jerk
    rows.append(qp[None] + s[:, None] * (q - qp)[None]); tp, qp = t, q
Q = np.concatenate(rows, 0)
import player_core as PC
Q = np.clip(Q, PC.JOINT_RANGE[:, 0] + 0.02, PC.JOINT_RANGE[:, 1] - 0.02)
N1 = len(Q); sh = N1 - N0
out = {}
for k, a in B.items():
    a = np.asarray(a)
    if a.ndim >= 1 and a.shape[0] == len(B["q_ref"]):
        head = {"q_ref": Q}.get(k, np.repeat(a[:1], N1, 0))                                       # kp, kd, bal, com_b, e_ref, phase, tilt_lim: i1's roll first-row value
        out[k] = np.concatenate([head, a[N0:]], 0)
    else:
        out[k] = a
for k in ("hover_row0", "hover_row1", "pace_row0", "pace_row1", "pace_back_row", "retry_row", "retry_restart_row"):
    if k in out and float(out[k]) >= 0:
        out[k] = np.asarray(float(out[k]) + sh, dtype=np.asarray(B[k]).dtype)
assert np.array_equal(out["q_ref"][N1:], C["q_ref"]) and np.array_equal(out["q_ref"][N1 - 1], qS)
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} exists (use --force)")
np.savez(OUT, **out)
sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
lay = LAY0.read_text()
old = re.search(r"traj_sha256: ([0-9a-f]{64})", lay).group(1)
lay = lay.replace(old, sha)
lay = re.sub(r"# sha256 of scripted/traj/[^\n]*", f"# sha256 of scripted/traj/{NAME}.npz (night/final_front/build_front_f3.py variant {V}: slow segmental waist-yaw roll over the right side + 2 s supine hold + getup_back_i2 rows unchanged; supine_gate on; sit-up/tuck push with the hands: normal hands only)", lay, count=1)
lay = lay.replace("  start_pose: prone\n", "  start_pose: prone\n  supine_gate: true                      # opt-in runner check: abort (damp) if not on the back at the end of the roll rows (runner/tests/test_supine_gate.py)\n", 1)
assert "supine_gate: true" in lay
LAY.write_text(lay)
print("rows", len(out["q_ref"]), "roll rows", N1, "shift", sh, "max |dq_ref| rad/s", float(np.abs(np.diff(out["q_ref"], axis=0)).max() / dt), "sha256", sha, LAY.name)
