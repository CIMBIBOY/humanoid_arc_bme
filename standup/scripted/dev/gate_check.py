"""Would the runner's SONIC gate (HandoverCfg: tilt<5 (PROTOCOL now 3), gyro<0.25, all |dq|<0.25, height>=0.70,
leg joints within 0.15 of SONIC default, held 0.5 s) open during the balancer hold? Time from plan end to gate."""
import sys, json
import numpy as np
sys.path.insert(0, "pydeps")
from gsim import Sim, KP0, KD0, DEFAULT
from player_core import Player, load_traj
from opt_stage import sample_cond
tr = load_traj(sys.argv[1]); N = int(sys.argv[2]); tilt_gate = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
rng = np.random.default_rng(11); out = []
for n in range(N):
    c = sample_cond(rng, nominal=(n == 0)); sim = Sim(c["rand"]); r2 = np.random.default_rng(c["seed"]); sim.reset_lying(r2, joint_noise=c["noise"], yaw=0.0)
    pl = Player(tr); pl.start(sim.q(), 0.0); t_end = None; hold = 0; gate_t = None; maxleg = []
    for i in range(int((tr["t_end"] * 3 + 10) / 0.02)):
        t = i * 0.02; cm = pl.step(t, sim.q(), sim.dq(), sim.d.qpos[3:7].copy(), sim.gyro())
        if cm["abort"]: break
        sim.step(cm["q"], gain=cm["kp"] / KP0, dgain=cm["kd"] / KD0)
        if cm["done"]:
            t_end = t_end or t
            q = sim.q(); legerr = float(np.abs(q[:12] - DEFAULT[:12]).max()); maxleg.append(legerr)
            ok = (sim.tilt_deg() < tilt_gate and np.abs(sim.gyro()).max() < 0.25 and np.abs(sim.dq()).max() < 0.25
                  and sim.pelvis_z() >= 0.70 and legerr <= 0.15)
            hold = hold + 1 if ok else 0
            if hold >= 25: gate_t = round(t - t_end, 2); break
            if t - t_end > 10: break
    out.append({"stood": t_end is not None, "gate_after_s": gate_t, "leg_err_med": round(float(np.median(maxleg)), 3) if maxleg else None})
print(json.dumps(out))
print("stood", sum(o["stood"] for o in out), "gate opened", sum(o["gate_after_s"] is not None for o in out), "of", N)
