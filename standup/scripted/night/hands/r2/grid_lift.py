import sys, itertools; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands'))
import numpy as np, bk, planedit as PE, hf_lib as H
from player_core import load_traj
from multiprocessing import Pool
BASE = load_traj('traj/getup_back_v1.npz')
cs = H.conditions(31, 12, cal=True); _rr = np.random.default_rng(9)
AS = [None, bk.SETS['E1']['asym'], bk.SETS['E2']['asym'], bk.SETS['E3']['asym']]
for k in (3, 6, 9): cs[k][0]['rand']['dmass'] = float(_rr.uniform(4.0, 4.6))
JOBS = [(c, y, AS[k % 4]) for k, (c, y) in enumerate(cs)]
def one(a):
    p, (c, y, asy) = a
    tr = PE.arm_lift(BASE, *p)
    r = bk.rollout(tr, c, y, asy, keep=True, t_max=9.3, hold=0.0); L = r['L']; t = np.asarray(L['t']); late = np.asarray(L['tilt'])[t > 3.5]
    i = min(int(9.0 / .02), len(t) - 1)
    return bool(late.max() < 45), r['t_floor'], r['t_self'], float(L['pitch'][i])
if __name__ == '__main__':
    pool = Pool(7); out = []
    swing = float(sys.argv[1]) if len(sys.argv) > 1 else 2.1
    for p in itertools.product((1.5, 1.7), (0.3,), (1.3, 1.5, 1.7), (0.2, 0.4), (0.3, 0.6)):
        pp = (p[0], p[1], p[2], p[3], p[4], 6.0, 8.5, swing)
        R = pool.map(one, [(pp, j) for j in JOBS])
        print(p, 'sit %d floor %.2f self %.2f dpitch max %.0f' % (sum(r[0] for r in R), np.mean([r[1] for r in R]), np.mean([r[2] for r in R]), max(abs(r[3] + 12) for r in R)), flush=True)
