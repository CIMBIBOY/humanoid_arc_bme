"""i2u = i2t with (a) forward-pitch guard keys (no pace rewind above 10 deg, abort above 40 deg) and (b) the lift rows 455..520
time-stretched (plateau 1.6x, smooth 8-row speed ramps = no velocity step) so that the lift is slow and a failed lift under-shoots
(falls back onto the seat) instead of overshooting forward. Every row-indexed key is mapped through the same warp."""
import numpy as np, hashlib, sys
from scipy.interpolate import CubicSpline
SRC = "../../traj/getup_back_i2t.npz"; DST = "../../traj/getup_back_i2u.npz"
R0, R1, STRETCH, RAMP = 455, 520, 1.6, 8
d = dict(np.load(SRC, allow_pickle=True)); T = len(d["q_ref"])
sm = lambda x: 3 * x * x - 2 * x ** 3
def warp(N):    # new local row j (0..N) -> old local position u (0..R1-R0); speed 1 at the ends, 1/STRETCH on the plateau
    j = np.arange(N + 1.0); w = np.minimum(sm(np.clip(j / RAMP, 0, 1)), sm(np.clip((N - j) / RAMP, 0, 1)))
    v = 1.0 / (1.0 + (STRETCH - 1.0) * w); u = np.concatenate([[0], np.cumsum(0.5 * (v[1:] + v[:-1]))]); return u
lo, hi = 40, 200
while lo < hi:                      # smallest N with u(N) >= R1-R0
    N = (lo + hi) // 2
    if warp(N)[-1] >= R1 - R0: hi = N
    else: lo = N + 1
N = lo; u = warp(N); u = u * ((R1 - R0) / u[-1])        # rescale the tiny excess so the end lands exactly on row R1
add = N - (R1 - R0)
def new_row(old):                   # old row index -> new row index
    old = float(old)
    if old <= R0: return int(round(old))
    if old >= R1: return int(round(old + add))
    return int(round(R0 + np.interp(old - R0, u, np.arange(N + 1.0))))
def rs(a, kind):
    a = np.asarray(a); seg_pos = R0 + u                 # old (fractional) rows of the N+1 new rows R0..R0+N
    if kind == "near": mid = a[np.clip(np.round(seg_pos).astype(int), 0, T - 1)]
    else:
        cs = CubicSpline(np.arange(T), a, axis=0); mid = cs(seg_pos) if kind == "cubic" else np.array([np.interp(seg_pos, np.arange(T), a[:, c]) for c in range(a.shape[1])]).T if a.ndim > 1 else np.interp(seg_pos, np.arange(T), a)
    return np.concatenate([a[:R0], mid, a[R1 + 1:]], 0)    # mid covers old rows R0..R1 (N+1 rows)
o = dict(d)
for k in ("q_ref",): o[k] = rs(d[k], "cubic")
for k in ("kp", "kd", "com_b", "e_ref", "tilt_lim"): o[k] = rs(d[k], "lin")
for k in ("bal", "phase"): o[k] = rs(d[k], "near")
for k, v in d.items():
    if k.endswith("_row") or k.endswith("_row0") or k.endswith("_row1"): o[k] = np.array(float(new_row(v)))
o["retry_row"] = np.array(float(R1 + add - 50))   # RETRY_WIN is a fixed 50 rows: the window must end at the last 180-deg tilt_lim row (R1+add) so the envelope check passes
o["pace_noback_pitch_deg"] = np.array(10.0); o["pace_abort_pitch_deg"] = np.array(40.0)
np.savez(DST, **o)
T2 = len(o["q_ref"]); print("T", T, "->", T2, "stretch rows", N, "add", add)
print({k: (int(d[k]), int(o[k])) for k in d if k.endswith(("_row", "_row0", "_row1"))})
print("sha256", hashlib.sha256(open(DST, "rb").read()).hexdigest())
