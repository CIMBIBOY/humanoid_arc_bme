"""Grid over Balancer gains on the rise test (placed squat -> stand -> 4 s hold, ILC feed-forward dev/ilc_off.npy),
12 randomised conditions each. python bal_grid.py --workers 2"""
import itertools, json, sys
from multiprocessing import Pool
import numpy as np, mujoco
from gsim import Sim, place_on_feet, stance_calib
from balance import Balancer
from traj import sym_pose, gain_profile, target_at
from opt_stage import sample_cond
import sim_rise as SR

g = gain_profile(leg=2.0, arm=3.0, waist=4.0); keys = SR.rise_keys(0, g); T = int((keys[-1][0] + 4) / 0.02)
off = np.load('dev/ilc_off.npy')
rng = np.random.default_rng(11); CONDS = [sample_cond(rng) for _ in range(12)]

def one(args):
    bal, c = args
    sim = Sim(c["rand"]); m, d = sim.m, sim.d
    place_on_feet(m, d, sim.qadr, sym_pose(SR.SQUAT)); d.qpos[2] += 0.005; mujoco.mj_forward(m, d); q0 = sim.q()
    for _ in range(25): sim.step(q0 + off[0], gain=g, dgain=np.sqrt(g))
    b = Balancer(**bal)
    for i in range(T):
        t = i * 0.02; tgt, gg = target_at(keys, t, q0); cb, er = stance_calib(sim, tgt)
        o, e = b(sim.q(), d.qpos[3:7].copy(), cb, er); sim.step(tgt + off[i] + o, gain=gg, dgain=np.sqrt(gg))
        if sim.pelvis_z() < 0.18: return 0
    return int(sim.pelvis_z() > 0.73 and sim.tilt_deg() < 10)

if __name__ == "__main__":
    grid = [dict(kx=kx, kv=kv, ky=ky, kvy=kvy) for kx, kv, ky, kvy in itertools.product([10, 15, 20], [2, 4, 6], [3, 5, 8], [1.0, 2.0, 3.0])]
    with Pool(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 2) as p:
        for bal in grid:
            r = p.map(one, [(bal, c) for c in CONDS])
            print(json.dumps({"bal": bal, "ok": int(sum(r)), "n": len(r)}), flush=True)
