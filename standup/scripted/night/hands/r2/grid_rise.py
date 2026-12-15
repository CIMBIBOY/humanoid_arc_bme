import sys, itertools; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands'))
import numpy as np, bk, planedit as PE, hf_lib as H
from player_core import load_traj
from multiprocessing import Pool
BASE = load_traj(sys.argv[1]); NPR = int(sys.argv[2])
cs = H.conditions(31, 12, cal=True); _rr = np.random.default_rng(9)
AS = [None, bk.SETS['E1']['asym'], bk.SETS['E2']['asym'], bk.SETS['E3']['asym']]
for k in (3, 6, 9): cs[k][0]['rand']['dmass'] = float(_rr.uniform(4.0, 4.6))
JOBS = [(c, y, AS[k % 4]) for k, (c, y) in enumerate(cs)]
ROWS = np.arange(462, len(BASE['q_ref']))
def build(p):
    A = PE.arm_abduct_rise(BASE, *p)
    A, _ = PE.com_compensate(BASE, A, ROWS)
    return PE.recalib_delta(BASE, A)
def one(a):
    tr, (c, y, asy) = a
    r = bk.rollout(tr, c, y, asy, keep=False, hold=1.0); return r['stood'], r['t_floor'], r['t_self']
if __name__ == '__main__':
    pool = Pool(NPR)
    for p in [(0.3,), (0.5,), (0.7,), (0.5, 10.0, 10.6, 16.0, 17.4), (0.5, 10.0, 10.6, 15.5, 17.4, -0.3), (0.5, 10.0, 10.6, 15.5, 17.4, 0.0, 0.3)]:
        tr = build(p); R = pool.map(one, [(tr, j) for j in JOBS])
        print(p, 'stood %d floor mean %.2f self mean %.2f' % (sum(r[0] for r in R), np.mean([r[1] for r in R]), np.mean([r[2] for r in R])), flush=True)
