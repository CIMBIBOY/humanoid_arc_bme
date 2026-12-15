"""Per-trial progress of a run_isaac_batch.sh run from the plug-in logs: batch_tilt.py NAME N"""
import sys
import numpy as np
name, n = sys.argv[1], int(sys.argv[2])
for k in range(n):
    try:
        d = np.load(f"isaac/{name}_k{k}.npz")
    except Exception:
        continue
    t = d["t"] - d["t"][0]; tl = d["tilt"]
    m = (t > 11) & (t < 17)
    at = [round(float(tl[np.argmin(abs(t - x))]), 1) for x in (13, 14, 16, 20, 24) if t[-1] >= x]
    print(k, "min tilt 11-17 s", round(float(tl[m].min()), 1) if m.any() else None, "tilt at 13/14/16/20/24 s", at)
