"""Hand-designed keyframes v0 (stage 1 + hand-tried tuck + statically balanced rise)."""
import json
import numpy as np
from traj import sym_pose
from gsim import DEFAULT
import stages as S
Q_LIE = sym_pose(S.LIE)
PATH = json.load(open(__import__("os").path.join(__import__("os").path.dirname(__file__), "dev/path_w0.json")))
D2 = [-2.0, 0.0, 0.6, -0.3, 0.24, 1.4, 0.25, 1.4, 0.0]
D3 = [-2.2, 0.0, 0.6, -0.3, 0.24, -0.8, 0.25, 1.2, 0.0]
E = [-2.5, 0.0, 2.8, -0.8, 0.24, -1.5, 0.25, 1.2, 0.0]
GA, GL = S.G_ARM, S.G_LEG
KEYS = [(t, q, g, "situp", False) for (t, q, g) in S.stage1_keys()] + [
    (9.0, sym_pose(D2), GL, "lean", False), (10.5, sym_pose(D3), GL, "lean", False),
    (13.0, sym_pose(E), GL, "tuck", False), (14.0, sym_pose(E), GL, "tuck", False),
    (16.0, sym_pose(PATH[0]), GL, "squat", False), (17.0, sym_pose(PATH[0]), GL, "squat", True)]
t = 17.0
for k in (2, 4, 6):
    t += 1.0
    KEYS.append((t, sym_pose(PATH[k]), GL, "rise", True))
KEYS.append((t + 1.0, DEFAULT.copy(), GL, "rise", True))
KEYS.append((t + 2.0, DEFAULT.copy(), GL, "stand", True))
BAL = dict(kx=20.0, kv=3.0, ky=8.0, kvy=1.2, max_shift=0.5)
