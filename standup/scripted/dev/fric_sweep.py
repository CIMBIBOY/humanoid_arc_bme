import sys, json
import numpy as np
sys.path.insert(0, "pydeps")
from evaluate import episode
from player_core import load_traj
tr = load_traj(sys.argv[1]); out = []
for f in [0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5]:
    oks = 0
    for s in range(3):
        r, _ = episode(tr, {"rand": {"friction": f}, "seed": 100 + s, "noise": 0.15}, 3.0, yaw=0.0)
        oks += r["ok"]
    out.append(f"{f}:{oks}/3")
print(sys.argv[1], " ".join(out))
