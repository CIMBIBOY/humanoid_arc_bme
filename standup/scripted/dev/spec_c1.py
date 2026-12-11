from spec_v0 import *
import sys, json
C1 = [-1.9, 0.15, 2.0, -0.6, 0.24, 1.2, 0.25, 1.5, 0.0]
C2 = [-1.0, 0.15, 1.8, -0.6, 0.0, 0.9, 0.25, 1.5, 0.0]
KEYS = [(t, q, g, "situp", False) for (t, q, g) in S.stage1_keys()] + [
    (9.0, sym_pose(C1), GL, "a", False), (11.0, sym_pose(C2), GL, "b", False), (12.0, sym_pose(C2), GL, "b", False)]
