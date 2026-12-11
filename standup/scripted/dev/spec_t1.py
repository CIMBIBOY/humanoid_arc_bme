from spec_v0 import *
E = [-2.5, 0.15, 2.8, -0.85, 0.24, -1.6, 0.1, 1.5, 0.0]
E2 = [-2.5, 0.15, 2.5, -0.85, 0.24, -1.6, 0.1, 1.5, 0.0]
KEYS = [(t, q, g, "situp", False) for (t, q, g) in S.stage1_keys()] + [
    (9.0, sym_pose(D2), GL, "lean", False), (10.5, sym_pose(D3), GL, "lean", False),
    (13.0, sym_pose(E), GL, "tuck", False), (14.0, sym_pose(E), GL, "tuck", False),
    (15.5, sym_pose(E2), GL, "squat", False), (17.0, sym_pose(E2), GL, "squat", False)]
