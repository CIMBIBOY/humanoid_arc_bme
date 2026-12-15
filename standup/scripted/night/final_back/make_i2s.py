"""getup_back_i2s = getup_back_i2 + an arm-only edit: shoulder roll OUTWARD (left +, right -) in the tuck window and in the rise window.
Everything else (legs, waist, gains, timing, balance refs, metadata) is copied bit for bit.  Each window is a 5th-order min-jerk ramp up, a plateau, a ramp down
(zero velocity and acceleration at both ends), so the arm command stays smooth (>= 0.4 s ramps).
    python make_i2s.py [--out ../../traj/getup_back_i2s.npz] [--tuck 0.25 --rise 0.40]
Windows (seconds of plan time):  tuck  [2.30 up 2.90 | plateau | 3.70 down 4.30]   rise [10.60 up 11.40 | plateau | 16.20 down 17.40]"""
import argparse, hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
TRAJ = HERE.parents[1] / "traj"
L_ROLL, R_ROLL = 16, 23

WINDOWS = {"tuck": (2.30, 2.90, 3.70, 4.30), "rise": (10.60, 11.40, 16.20, 17.40)}


def minjerk(x):
    x = np.clip(x, 0.0, 1.0)
    return 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5


def window(t, a, b, c, d):
    return minjerk((t - a) / (b - a)) * (1.0 - minjerk((t - c) / (d - c)))


def build(src, amp_tuck, amp_rise):
    d = {k: src[k] for k in src.files}
    q = d["q_ref"].astype(float).copy()
    t = np.arange(len(q)) * float(d["dt"])
    droll = amp_tuck * window(t, *WINDOWS["tuck"]) + amp_rise * window(t, *WINDOWS["rise"])
    q[:, L_ROLL] += droll
    q[:, R_ROLL] -= droll
    d["q_ref"] = q
    return d, droll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(TRAJ / "getup_back_i2.npz"))
    ap.add_argument("--out", default=str(TRAJ / "getup_back_i2s.npz"))
    ap.add_argument("--tuck", type=float, default=0.25)
    ap.add_argument("--rise", type=float, default=0.40)
    a = ap.parse_args()
    src = np.load(a.src, allow_pickle=True)
    d, droll = build(src, a.tuck, a.rise)
    for k in src.files:                        # everything but q_ref is identical
        if k != "q_ref":
            assert np.array_equal(src[k], d[k]) if src[k].dtype != object else True
    q0, q1 = src["q_ref"], d["q_ref"]
    changed = np.where(np.abs(q1 - q0).max(0) > 0)[0]
    assert set(changed.tolist()) <= {L_ROLL, R_ROLL}, changed
    np.savez(a.out, **d)
    sha = hashlib.sha256(Path(a.out).read_bytes()).hexdigest()
    dt = float(src["dt"])
    jerk = np.abs(np.diff(droll, 3)).max() / dt ** 3
    print(f"wrote {a.out}  sha256 {sha}\n changed joints {changed.tolist()}  max|d roll| {np.abs(droll).max():.3f} rad  max rate {np.abs(np.diff(droll)).max()/dt:.3f} rad/s  max jerk {jerk:.2f} rad/s^3")


if __name__ == "__main__":
    main()
