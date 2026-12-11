import json, sys
import numpy as np
sys.path.insert(0, "pydeps")
from evaluate import episode
from player_core import load_traj
tr = load_traj(sys.argv[1]); b = json.load(open(sys.argv[2]))
for ci in [int(c) for c in sys.argv[3].split(",")]:
    res, shots = episode(tr, b["conds"][ci], 3.0, yaw=0.0, log_all=True, frames=len(sys.argv) > 4, frame_dt=0.5)
    z = np.array(res["log"]["z"]); ph = res["log"]["phase"]
    print(ci, res["ok"], "z@" + " ".join(f"{z[i]:.2f}" for i in range(0, len(z), 50)))
    if len(sys.argv) > 4:
        from gsim import render_sheet; render_sheet(shots[20:], sys.argv[4] + f"_c{ci}.png")
