"""Swing metrics of the get-up -> SONIC swap from runner logs (50 Hz npz: t, q, dq, quat, gyro, phase, meta['phases']).
Window = first W s (default 3) after the gate opened (phase GATE_OPEN).  Works on robot logs and on Isaac swap runs.
  swap_metrics.py [--w 3] FILE_OR_DIR ...   (a dir = every *_runner_k*.npz in it, with result.json cycle info if present)
Metrics: pitch range (min/max deg, p2p), peak |pitch gyro| (gyro y), peak |roll gyro| (gyro x), peak leg joint speed (|dq| of motors 0-11; leg_dq_p99 = 99th percentile over ticks of the max over the 12 joints, robust to Isaac contact spikes),
         pitch/roll at the gate; tilt max over the window (deg, from the IMU quaternion).
"""
import argparse, glob, json, os, sys
import numpy as np


def pr(q):
    w, x, y, z = q.T
    pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
    roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))
    return pitch, roll, tilt


def metrics(f, W=3.0):
    d = np.load(f, allow_pickle=True)
    ph = json.loads(str(d["meta"]))["phases"]
    hit = np.where(d["phase"] == ph.index("GATE_OPEN"))[0]
    if not len(hit):
        return None
    g = int(hit[0])
    t = d["t"]
    sl = slice(g, g + int(round(W * 50)))
    p, r, tl = pr(d["quat"])
    if len(t[sl]) < int(W * 50) - 2:
        return None
    pre = slice(max(0, g - 25), g)
    return dict(file=os.path.basename(f), n=len(t[sl]), gyro_gate=float(np.linalg.norm(d["gyro"][pre], axis=1).mean()),
                pitch_gate=float(p[g]), pitch_min=float(p[sl].min()), pitch_max=float(p[sl].max()), pitch_p2p=float(np.ptp(p[sl])),
                gy_pitch_peak=float(np.abs(d["gyro"][sl, 1]).max()), gy_roll_peak=float(np.abs(d["gyro"][sl, 0]).max()),
                leg_dq_peak=float(np.abs(d["dq"][sl, :12]).max()), leg_dq_p99=float(np.percentile(np.abs(d["dq"][sl, :12]).max(axis=1), 99)), tilt_max=float(tl[sl].max()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--w", type=float, default=3.0)
    a = ap.parse_args()
    rows = []
    for p in a.paths:
        fs = sorted(glob.glob(os.path.join(p, "*_runner_k*.npz"))) if os.path.isdir(p) else [p]
        for f in fs:
            m = metrics(f, a.w)
            if m:
                rows.append(m)
                print(" ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()))
    if len(rows) > 1:
        keys = [k for k in rows[0] if isinstance(rows[0][k], float)]
        print("MEAN " + " ".join(f"{k}={np.mean([r[k] for r in rows]):.2f}" for k in keys))
        print("MAX  " + " ".join(f"{k}={np.max([r[k] for r in rows]):.2f}" for k in keys))
