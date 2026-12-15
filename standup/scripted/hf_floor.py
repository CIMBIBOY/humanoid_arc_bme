"""Floor-phase keyframe rollouts (family A). keys = [(t_end, q29, gain29)]; no Player (open-loop keyframes), monitor on."""
import numpy as np, mujoco
import hf_lib as H
from gsim import Sim, KP0, KD0
from traj import target_at, sym_pose
import hf_plan as HP

def gains(leg=2.0, waist=4.0, arm=2.0, wrist=1.0):
    g = np.ones(29); g[0:12] = leg; g[12:15] = waist; g[15:29] = arm; g[[19, 20, 21, 26, 27, 28]] = wrist
    return g

def rollout(keys, cond=None, yaw=0.0, tend=None, log=True, noise=0.0):
    cond = cond or {"rand": {}, "seed": 0, "noise": 0.0}
    sim = Sim(cond["rand"]); rng = np.random.default_rng(cond["seed"])
    sim.reset_lying(rng, joint_noise=cond["noise"], yaw=yaw, q_lying=None)
    mon = H.Monitor(sim, H.eff_scale_from())
    tend = keys[-1][0] if tend is None else tend
    q0 = sim.q()
    L = {"t": [], "z": [], "tilt": [], "com": [], "pel": [], "R": [], "feet": [], "clear": [], "tau": [], "q": []}
    n = int(round(tend / 0.02))
    for i in range(n):
        t = i * 0.02
        tgt, g = target_at(keys, t, q0)
        H.step_mon(sim, tgt, g, np.sqrt(g), mon)
        if log:
            L["t"].append(t); L["z"].append(sim.pelvis_z()); L["tilt"].append(sim.tilt_deg()); L["com"].append(sim.com())
            L["pel"].append(sim.d.qpos[0:3].copy()); L["R"].append(sim.R().copy())
            L["feet"].append(np.array([sim.d.xpos[b][:2] for b in sorted(sim.foot_bodies)]).mean(0))
            L["clear"].append(mon.min_clear); L["tau"].append(sim.tau.copy()); L["q"].append(sim.q())
    return sim, mon, L
