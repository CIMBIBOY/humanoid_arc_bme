"""v1: stage 1 sit-up (hand design) -> lean forward with long legs -> tuck straight into a deep squat whose COM is over
the feet (found by dev/seat_static.py: hip -2.5, roll 0.3, knee 2.8, ankle -0.7, waist 0.24, arms forward) -> statically
balanced rise (design_rise.py, COM 4.5 cm ahead of the ankle) -> SONIC default pose, balancer on from the rise."""
import json, os
import numpy as np
from traj import sym_pose
from gsim import DEFAULT
import stages as S
HERE = os.path.dirname(os.path.abspath(__file__))
Q_LIE = sym_pose(S.LIE)
PATH = json.load(open(os.path.join(HERE, "dev/path_s.json")))
T_TUCK = float(os.environ.get("T_TUCK", 2.5))
T_RISE = float(os.environ.get("T_RISE", 1.2))
GA, GL = S.G_ARM, S.G_LEG.copy()
GL[[4, 5, 10, 11]] = float(os.environ.get("ANKLE_GAIN", 4.0))
KEYS = [(t, q, g, "situp", False) for (t, q, g) in S.stage1_keys()] + [
    (9.0, sym_pose(S.D2), GL, "lean", False), (10.5, sym_pose(S.D3), GL, "lean", False),
    (10.5 + T_TUCK, sym_pose(PATH[0]), GL, "tuck", False), (11.5 + T_TUCK, sym_pose(PATH[0]), GL, "tuck", False)]
t = 11.5 + T_TUCK
for k in (2, 4, 6):
    t += T_RISE
    KEYS.append((t, sym_pose(PATH[k]), GL, "rise", True))
KEYS.append((t + T_RISE, DEFAULT.copy(), GL, "rise", True))
KEYS.append((t + T_RISE + 1.0, DEFAULT.copy(), GL, "stand", True))
BAL = dict(kx=10.0, kv=2.0, ky=5.0, kvy=1.0, max_shift=0.5)
