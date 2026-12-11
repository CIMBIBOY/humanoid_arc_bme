from spec_v0 import *
import os
v = os.environ.get("CV", "")
C1 = [-1.9, 0.15, 2.4, -0.75, 0.24, 0.6, 0.25, 1.5, 0.0]
C2 = [-1.3, 0.15, 2.2, -0.75, 0.0, 0.5, 0.25, 1.5, 0.0]
if v: 
    import json; C1, C2 = json.loads(v)
KEYS = [(t, q, g, "situp", False) for (t, q, g) in S.stage1_keys()] + [
    (9.0, sym_pose(C1), GL, "a", False), (11.0, sym_pose(C2), GL, "b", False), (12.0, sym_pose(C2), GL, "b", False)]
