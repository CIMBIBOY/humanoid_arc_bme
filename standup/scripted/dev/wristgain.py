import sys, numpy as np
z = dict(np.load(sys.argv[1])); g = float(sys.argv[3]); W = [19, 20, 21, 26, 27, 28]
from gsim import KP0, KD0
kp = z["kp"].copy(); kd = z["kd"].copy()
kp[:, W] = np.maximum(kp[:, W], KP0[W] * g); kd[:, W] = np.maximum(kd[:, W], KD0[W] * np.sqrt(g))
z["kp"], z["kd"] = kp, kd; np.savez(sys.argv[2], **z)
