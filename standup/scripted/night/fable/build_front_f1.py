"""build_front_f1.py : getup_front_f1 = structured keyframed roll (Design A, roll over the LEFT side, slow) + the back part of getup_front_i1
(= getup_back_i2 rows: sit-up, tuck, squat, rise, stand; row keys shifted).  numpy only (no MuJoCo, no traj_dict).
STATUS 2026-12-14: UNTESTED IN ISAAC. Keyframes are a paper design (no FK / clearance check was run). The sit-up / tuck rows are i2's, UNCHANGED:
they push on the floor with the hands (Isaac: up to ~1000 N per hand) -> limits (a) and (f) are NOT met there. DO NOT run on the robot.
  python build_front_f1.py            -> traj/getup_front_f1.npz + runner/layout_scripted_g1_front_f1.yaml (sha256 pinned); refuses to overwrite unless --force
Joint order: L leg 0-5 (hip p,r,y, knee, ankle p,r), R leg 6-11, waist y,r,p 12-14, L arm 15-21 (sh p,r,y, elbow, wrist r,p,y), R arm 22-28."""
import hashlib, re, sys
from pathlib import Path
import numpy as np
ST = Path("/home/satiadmin/isaacsim/wt_night_front/standup")
SRC = ST / "scripted/traj/getup_front_i1.npz"; OUT = ST / "scripted/traj/getup_front_f1.npz"
LAY0 = ST / "runner/layout_scripted_g1_front_i1.yaml"; LAY = ST / "runner/layout_scripted_g1_front_f1.yaml"
sys.path.insert(0, str(ST / "scripted"))
B = dict(np.load(SRC, allow_pickle=True))
N0 = int((B["phase"] == 0).sum())                       # i1 roll rows (292)
q0, qS = B["q_ref"][0].copy(), B["q_ref"][N0].copy()   # prone start row, i2 supine first row

def P(base, **kw):
    q = base.copy()
    for k, v in kw.items():
        q[int(k[1:])] = v
    return q
# world-up in the torso frame during the roll (phi: 0 prone, 90 left side down, 180 supine) = (-cos phi, -sin phi, 0).
# Left arm overhead (shoulder pitch -2.9), elbow +0.5 (forearm 30 deg away from the head), shoulder yaw ~ -phi keeps the forearm pointing at the sky.
K = []
z = np.zeros(29)
k1 = P(q0, j22=1.2, j23=-0.35, j25=1.5, j15=0.3, j16=0.5, j18=1.4)                       # 1 unload both arms; right arm back, hand up
K.append((2.0, k1))
k2 = P(k1, j12=-0.6, j0=-0.6, j1=0.5, j3=0.9)                                             # 1 tilt 35-45 deg onto the right side (left knee pushes, waist twists)
K.append((4.5, k2))
k3 = P(k2, j15=0.0, j16=1.6, j17=0.0, j18=0.5)                                            # 2 left arm abducts through the air
K.append((6.5, k3))
k4 = P(k3, j15=-2.9, j16=0.1, j17=0.25, j18=0.5)                                          # 2 left arm overhead, forearm vertical, elbow beside the head
K.append((9.0, k4))
k5 = P(k4, j12=0.0, j0=0.0, j1=0.0, j3=0.05)                                              # body flat again, left leg straight
K.append((11.0, k5))
k6 = P(k5, j12=0.87, j6=0.5, j7=0.3, j9=0.3, j17=-0.35)                                   # 3 leg-led log roll: right leg crosses behind, waist yaw leads by 50 deg
K.append((13.5, k6))
k7 = P(k6, j6=0.8, j9=0.6, j17=-1.45, j22=0.3, j23=-0.5, j25=1.4)                         # side-lying, right foot behind as kickstand; 4 shoulder yaw counter-rotates
K.append((16.5, k7))
k8 = P(k7, j12=0.3, j6=0.3, j9=0.3, j17=-2.3, j22=-0.8, j23=-0.3, j25=0.6)                # 5 right arm swings forward through free air (60..120 deg of roll)
K.append((19.5, k8))
k9 = P(k8, j12=0.0, j6=0.0, j7=0.0, j9=0.05, j17=-2.58, j22=-0.6, j23=-0.25, j25=0.4)     # supine, right arm in front of the chest
K.append((22.0, k9))
k10 = P(k9, j15=-1.5, j16=0.25, j17=0.0, j18=0.5)                                         # left arm comes down through the air above the chest
K.append((24.5, k10))
K.append((27.0, qS)); K.append((28.0, qS))                                                # join to i2's supine first row, 1 s hold
dt = 0.02
rows = []; tp, qp = 0.0, q0
for (t, q) in K:
    n = int(round((t - tp) / dt))
    s = (np.arange(1, n + 1) / n); s = 10 * s**3 - 15 * s**4 + 6 * s**5                   # min-jerk
    rows.append(qp[None] + s[:, None] * (q - qp)[None]); tp, qp = t, q
Q = np.concatenate(rows, 0)
try:
    import player_core as PC
    Q = np.clip(Q, PC.JOINT_RANGE[:, 0] + 0.02, PC.JOINT_RANGE[:, 1] - 0.02)
except Exception as e:  # noqa: BLE001
    print("no JOINT_RANGE clip:", e)
N1 = len(Q); sh = N1 - N0
out = {}
for k, a in B.items():
    a = np.asarray(a)
    if a.ndim >= 1 and a.shape[0] == len(B["q_ref"]):
        head = {"q_ref": Q}.get(k, np.repeat(a[:1], N1, 0))                               # kp, kd, bal, com_b, e_ref, phase, tilt_lim: the roll's first-row value
        out[k] = np.concatenate([head, a[N0:]], 0)
    else:
        out[k] = a
for k in ("hover_row0", "hover_row1", "pace_row0", "pace_row1", "pace_back_row", "retry_row", "retry_restart_row"):
    if k in out and float(out[k]) >= 0:
        out[k] = np.asarray(float(out[k]) + sh, dtype=np.asarray(B[k]).dtype)
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} exists (use --force)")
np.savez(OUT, **out)
sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
lay = LAY0.read_text()
old = re.search(r"traj_sha256: ([0-9a-f]{64})", lay).group(1)
lay = lay.replace(old, sha)
lay = re.sub(r"# sha256 of scripted/traj/[^\n]*", "# sha256 of scripted/traj/getup_front_f1.npz (night/fable/build_front_f1.py: keyframed Design-A roll + i2 back rows; UNTESTED in Isaac, sit-up/tuck still push with the hands: DO NOT run on the robot)", lay, count=1)
LAY.write_text(lay)
print("rows", len(out["q_ref"]), "roll rows", N1, "shift", sh, "max |dq_ref| rad/s", float(np.abs(np.diff(out["q_ref"], axis=0)).max() / dt), "sha256", sha)
