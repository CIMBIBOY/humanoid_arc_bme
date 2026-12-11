import json, sys
import numpy as np
sys.path.insert(0, "pydeps")
import stages
from opt_stage import make_start, sample_cond
from traj import play
from gsim import J
b = json.load(open(sys.argv[1])); st = stages.STAGES[b["stage"]]; N = int(sys.argv[2])
x = np.array(b["x"]); prefix, t0 = st.prefix(); keys = prefix + st.keys_from_x(x, t0)
rng = np.random.default_rng(7); out = []
for n in range(N):
    c = sample_cond(rng, nominal=(n == 0)); sim, qs = make_start(c, st)
    play(sim, keys, t0, keys[-1][0] + 1.0, q_start=qs)
    R = sim.R(); fwd = R[:, 0]  # pelvis x axis
    out.append((round(sim.pelvis_z(), 2), round(sim.tilt_deg()), round(float(fwd[2]), 2), round(c["rand"].get("friction", 1.0), 2)))
for o in out: print(o)
print("squat (z>0.2, tilt<45):", sum(1 for o in out if o[0] > 0.2 and o[1] < 45), "/", N)
