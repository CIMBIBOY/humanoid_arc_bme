"""arm plan edits used in the hands night (absolute override blended by a trapezoid window; mirror signs for the right arm)."""
import numpy as np, planedit as PE
# joint index: L 15 pitch, 16 roll, 17 yaw, 18 elbow, 19 wrist roll, 20 wrist pitch, 21 wrist yaw ; R = +7
SG = {0: 1, 1: -1, 2: -1, 3: 1, 4: -1, 5: 1, 6: -1}
def win(t, t0, t1, t2, t3):
    return PE.smooth(t, t0, t1) * (1 - PE.smooth(t, t2, t3))
def override(tr, k, val, t0, t1, t2, t3):
    """k = arm joint 0..6 (pitch, roll, yaw, elbow, wroll, wpitch, wyaw); val = target for the LEFT joint (right gets the mirrored sign)."""
    tr = dict(tr); q = np.asarray(tr['q_ref'], float).copy(); t = PE.tvec(tr); w = win(t, t0, t1, t2, t3)
    q[:, 15 + k] = (1 - w) * q[:, 15 + k] + w * val
    q[:, 22 + k] = (1 - w) * q[:, 22 + k] + w * (SG[k] * val)
    tr['q_ref'] = q; return tr
def offset(tr, k, dval, t0, t1, t2, t3):
    tr = dict(tr); q = np.asarray(tr['q_ref'], float).copy(); t = PE.tvec(tr); w = win(t, t0, t1, t2, t3)
    q[:, 15 + k] += w * dval; q[:, 22 + k] += w * SG[k] * dval
    tr['q_ref'] = q; return tr
