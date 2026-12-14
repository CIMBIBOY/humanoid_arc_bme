"""finger posture plan key hand_q (T, 14), model joint order: left thumb0,1,2, middle0,1, index0,1, right thumb0,1,2, index0,1, middle0,1 (rad).
Dex3 joint limits: left thumb_2 [0, 2.09], middle_0 [-1.83, 0.19], middle_1 [-2.09, 0], index like middle; right mirrored."""
import numpy as np, planedit as PE, arm
def curl(a_thumb=1.5, b_prox=1.5, c_dist=1.8):
    return np.array([0, 0, a_thumb, -b_prox, -c_dist, -b_prox, -c_dist,   0, 0, -a_thumb, b_prox, c_dist, b_prox, c_dist], float)
def with_hand(tr, pose, t0, t1, t2, t3):
    """pose reached at t1 (ramp from open from t0), held to t2, open again at t3."""
    tr = dict(tr); t = PE.tvec(tr); w = arm.win(t, t0, t1, t2, t3)
    tr['hand_q'] = w[:, None] * np.asarray(pose, float)[None, :]
    return tr
