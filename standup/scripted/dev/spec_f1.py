from spec_v0 import *
F1 = [-2.0, 0.7, 1.2, -0.4, 0.24, 0.0, 0.2, 1.5, 0.0]
F2 = [-2.4, 0.7, 1.6, -0.6, 0.24, -0.7, 0.1, 1.5, 0.0]
F3 = [-2.5, 0.7, 2.3, -0.85, 0.24, -0.9, 0.1, 1.5, 0.0]
F4 = [-2.3, 0.5, 2.0, -0.85, 0.24, -0.9, 0.1, 1.5, 0.0]
KEYS = [(t, q, g, "situp", False) for (t, q, g) in S.stage1_keys()] + [
    (9.0, sym_pose(F1), GL, "a", False), (11.0, sym_pose(F2), GL, "b", False),
    (13.0, sym_pose(F3), GL, "c", False), (15.0, sym_pose(F4), GL, "d", False), (16.0, sym_pose(F4), GL, "d", False)]
