import sys, numpy as np
z = dict(np.load(sys.argv[1])); gp = float(sys.argv[3]); gd = float(sys.argv[4]); W = [19, 20, 21, 26, 27, 28]
from gsim import KP0, KD0
z["kp"] = z["kp"].copy(); z["kd"] = z["kd"].copy()
z["kp"][:, W] = KP0[W] * gp; z["kd"][:, W] = KD0[W] * gd; np.savez(sys.argv[2], **z)
