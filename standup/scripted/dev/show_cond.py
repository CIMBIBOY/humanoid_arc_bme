import json, sys
import numpy as np
sys.path.insert(0, "pydeps")
import stages
from gsim import Sim, Camera, render_sheet
from traj import play
from opt_stage import make_start
b = json.load(open(sys.argv[1])); st = stages.STAGES[b["stage"]]; ci = int(sys.argv[3])
x = np.array(b["x"]); prefix, t0 = st.prefix(); keys = prefix + st.keys_from_x(x, t0)
sim, q_start = make_start(b["conds"][ci], st)
cam = Camera(sim.m); shots = []
def on(s, t):
    if abs((t / 0.4) - round(t / 0.4)) < 1e-6:
        shots.append((cam.shot(s), f"t={t:.1f} z={s.pelvis_z():.2f} tilt={s.tilt_deg():.0f}"))
play(sim, keys, t0, keys[-1][0] + st.HOLD, q_start=q_start, on_step=on)
render_sheet(shots, sys.argv[2])
print([round(k[0],2) for k in keys])
