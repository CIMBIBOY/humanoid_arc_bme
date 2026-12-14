"""build_front.py OUT.npz ROLL.json BASE_BACK.npz  -> roll (Isaac-tuned keys) + base back plan, via hf_front_plan.plan_roll."""
import sys, json, os
S = "/home/satiadmin/isaacsim/wt_night_front/standup/scripted"
sys.path[:0] = [S, S + "/night/front", S + "/night/isaac_getup"]
os.environ.setdefault("GR00T_WBC_DIR", "/home/satiadmin/isaacsim/GR00T-WholeBodyControl")
import numpy as np
import cma_roll as R, hf_front_plan as FP, plan_lib as P
out, rj, base = sys.argv[1:4]
x = np.array(json.load(open(rj))["x"])
keys = R.keys_from(x)
tr = FP.plan_roll([(t, q, g, "roll", False) for (t, q, g) in keys], base=base, extras=True)
print("N1", tr["N1"], "T", tr["T"], P.PE.save(tr, out) if False else "")
P.PE.save(tr, out)
print(P.PC.validate(P.PC.load_traj(out), need_envelope=True))
