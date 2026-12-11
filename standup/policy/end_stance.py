"""MuJoCo: end-of-episode stance metrics for a policy (pelvis tilt, leg error, hip yaw), N randomised supine runs.
    STANDUP_NO_TARGET_LIMITS=1 python.sh end_stance.py POLICY N SECONDS"""
import json, math, sys
import numpy as np
import mj_sim
pol = mj_sim.load_policy(sys.argv[1]); N = int(sys.argv[2]); T = float(sys.argv[3])
rng = np.random.default_rng(21); rows = []
for ep in range(N):
    sim = mj_sim.Sim(floor_friction=rng.uniform(0.5, 1.1)); sim.reset_lying(rng)
    stood = False; z_hist = []
    for i in range(int(T / 0.02)):
        sim.step(pol(sim.obs())); z_hist.append(sim.pelvis_z())
    R = sim.d.xmat[sim.pelvis].reshape(3, 3)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))
    e = sim.d.qpos[sim.qadr] - sim.default
    z = np.array(z_hist); k = int(3.0 / 0.02)
    rows.append({"ep": ep, "final_z": round(z[-1], 3), "up_last3s": bool((z[-k:] > 0.65).all()), "pelvis_tilt_deg": round(tilt, 1),
                 "leg_err": round(float(np.abs(e[:12]).max()), 2), "hip_yaw": [round(float(e[2]), 2), round(float(e[8]), 2)],
                 "arm_err": round(float(np.abs(e[15:]).max()), 2)})
    print(json.dumps(rows[-1]), flush=True)
st = [r for r in rows if r["up_last3s"]]
print(json.dumps({"summary": sys.argv[1], "N": N, "standing_last3s": len(st),
                  "tilt_median": float(np.median([r["pelvis_tilt_deg"] for r in st])) if st else None,
                  "leg_err_median": float(np.median([r["leg_err"] for r in st])) if st else None,
                  "tilt_le3_and_leg_le0.15": sum(r["pelvis_tilt_deg"] <= 3 and r["leg_err"] <= 0.15 for r in st)}))
