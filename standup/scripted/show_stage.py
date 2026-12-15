"""Render a stage candidate (best.json from opt_stage.py), nominal conditions: python show_stage.py runs/x/best.json out.png [t_from]"""
import json, sys
import numpy as np
sys.path.insert(0, "pydeps")
import stages
from gsim import Sim, Camera, render_sheet
from traj import play
b = json.load(open(sys.argv[1])); st = stages.STAGES[b["stage"]]
x = np.array(b["x"]); prefix, t0 = st.prefix(); keys = prefix + st.keys_from_x(x, t0)
t_from = float(sys.argv[3]) if len(sys.argv) > 3 else t0 - 1.0
sim = Sim(); rng = np.random.default_rng(0); sim.reset_lying(rng, joint_noise=0.0, yaw=0.0)
cam = Camera(sim.m); shots = []
def on(s, t):
    if t >= t_from and abs((t / 0.5) - round(t / 0.5)) < 1e-6:
        shots.append((cam.shot(s), f"t={t:.1f} z={s.pelvis_z():.2f} tilt={s.tilt_deg():.0f}"))
play(sim, keys, 0.0, keys[-1][0] + st.HOLD, on_step=on)
render_sheet(shots, sys.argv[2])
print("keys", [round(k[0], 2) for k in keys], "cost", b["cost"], b["infos"][0])
