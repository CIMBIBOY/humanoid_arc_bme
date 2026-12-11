"""Compact trace of a plug-in step log: plug_trace.py isaac/NAME_kK.npz [t0 t1]"""
import sys
import numpy as np
d = np.load(sys.argv[1]); t = d["t"] - d["t"][0]
a, b = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (8.0, 24.0)
for i in range(len(t)):
    if a <= t[i] <= b and i % 25 == 0:
        q = d["q"][i]
        print(f"{t[i]:5.1f} tilt {float(d['tilt'][i]):5.1f} wP {q[20]:5.2f} hipP {q[0]:5.2f} knee {q[3]:4.2f} ank {q[4]:5.2f} shP {q[15]:5.2f} elb {q[18]:4.2f}")
