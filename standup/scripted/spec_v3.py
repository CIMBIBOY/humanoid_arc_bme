"""v3: stage 1 sit-up (hand design, 0-7 s) + the CMA-optimised sit -> squat stage (runs/<RUN>/best.json, stage 'push' or
'crab': hands behind the hips, tuck, push forward over the feet, arms forward, ending at PATH0) + the statically balanced
rise from PATH0 (dev/path_w0.json, design_rise.py, COM 4 cm ahead of the ankle) + SONIC default pose. Balancer on from
the rise."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "pydeps"))
from traj import sym_pose
from gsim import DEFAULT
import stages as S
Q_LIE = sym_pose(S.LIE)
RUN = os.environ.get("RUN", "runs/push1/best.json")
B = json.load(open(os.path.join(HERE, RUN)))
ST = S.STAGES[B["stage"]]
PATH = json.load(open(os.path.join(HERE, "dev/path_w0.json")))
T_RISE = float(os.environ.get("T_RISE", 1.0))
HOLD_SQ = float(os.environ.get("HOLD_SQ", 1.0))
GL = S.G_LEG.copy()
GL[[4, 5, 10, 11]] = float(os.environ.get("ANKLE_GAIN", 2.0))
prefix, t0 = ST.prefix()
KEYS = [(t, q, g, "situp", False) for (t, q, g) in prefix]
_tk = ST.keys_from_x(np.array(B["x"]), t0)
BAL_TUCK = int(os.environ.get("BAL_TUCK", 0))  # balancer (with hip strategy) on for the last BAL_TUCK push keys
for j, (t, q, g) in enumerate(_tk):
    KEYS.append((t, q, g, "tuck", j >= len(_tk) - BAL_TUCK))
t = KEYS[-1][0] + HOLD_SQ
BAL_K = int(os.environ.get("BAL_K", 0))  # balancer on from rise key BAL_K (0 = already in the squat hold)
PUSHBACK = os.environ.get("PUSHBACK")  # "sh,elbow,dur": arms push the body back onto flat feet before the rise
if PUSHBACK:
    sh, el, du = (float(v) for v in PUSHBACK.split(","))
    pb = list(PATH[0]); pb[5], pb[7] = sh, el
    KEYS.append((KEYS[-1][0] + du, sym_pose(pb), GL, "squat", False))
    t = KEYS[-1][0] + HOLD_SQ
KEYS.append((t, sym_pose(PATH[0]), GL, "squat", BAL_K == 0))
for i, k in enumerate((2, 4, 6)):
    t += T_RISE
    KEYS.append((t, sym_pose(PATH[k]), GL, "rise", i + 1 >= BAL_K))
KEYS.append((t + T_RISE, DEFAULT.copy(), GL, "rise", True))
KEYS.append((t + T_RISE + 1.0, DEFAULT.copy(), GL, "stand", True))
BAL = dict(kx=10.0, kv=2.0, ky=5.0, kvy=1.0, max_shift=0.5, hip_k=float(os.environ.get("HIP_K", 0.0)))

# retry: at the start of the squat hold, if the robot is back on its seat/back, play everything again (player_core)
RETRY_MAX = int(os.environ.get("RETRY_MAX", 0))
RETRY_ROW = int(round([k[0] for k in KEYS if k[3] == "tuck"][-1] / 0.02)) + 10
