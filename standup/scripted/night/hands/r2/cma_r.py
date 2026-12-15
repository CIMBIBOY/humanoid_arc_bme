"""Stage R: arm offsets for squat / rise (t 10.4 .. 17.8 s) on top of a stage-S plan, with COM compensation (ankle pitch) so the planned COM over the feet is unchanged.
python cma_r.py NPROCS OUT.json GENS BASE_PLAN.npz"""
import sys, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands'))
import numpy as np, cma, bk, planedit as PE, hf_lib as H
from player_core import load_traj
from multiprocessing import Pool
NP = int(sys.argv[1]); OUT = sys.argv[2]; GENS = int(sys.argv[3]); BASE = load_traj(sys.argv[4])
KN = (10.4, 11.4, 12.4, 13.4, 14.4, 15.4, 16.6, 17.8); NA = len(KN) - 1
cs = H.conditions(31, 12, cal=True)
_rr = np.random.default_rng(9)
AS = [None, bk.SETS['E1']['asym'], bk.SETS['E2']['asym'], bk.SETS['E3']['asym']]
for k in (3, 6, 9): cs[k][0]['rand']['dmass'] = float(_rr.uniform(4.0, 4.6))
JOBS = [(c, y, AS[k % 4]) for k, (c, y) in enumerate(cs)]
LO = np.tile([-0.8, -0.2, -0.8], NA); HI = np.tile([0.8, 1.0, 0.8], NA)
ROWS = np.arange(462, len(BASE['q_ref']))
def tr_of(x, comp=True):
    A = PE.arm_edit2(BASE, np.asarray(x).reshape(NA, 3), anchors=KN, ramp0=9.5)
    if comp:
        A, _ = PE.com_compensate(BASE, A, ROWS)
        A = PE.recalib_delta(BASE, A)
    return A
def one(a):
    tr, (c, y, asy) = a
    r = bk.rollout(tr, c, y, asy, keep=True, hold=1.0)
    L = r['L']; i = min(int(9.3 / 0.02), len(L['tfl']) - 1)          # only the contacts after 9.3 s belong to this stage
    return dict(st=bool(r['stood']), tf=float(L['tfl'][-1] - L['tfl'][i]), ts=float(L['tse'][-1] - L['tse'][i]))
def evalx(pool, x, detail=False):
    tr = tr_of(x); R = pool.map(one, [(tr, j) for j in JOBS])
    J = np.mean([(0 if r['st'] else 6) + 3 * min(1, r['tf']) + 3 * min(1, r['ts']) for r in R]) + 0.3 * np.mean([r['tf'] + r['ts'] for r in R]) + 0.02 * np.sum(np.abs(x))
    if detail: return J, dict(stood=sum(r['st'] for r in R), tf=[round(r['tf'], 2) for r in R], ts=[round(r['ts'], 2) for r in R])
    return J
if __name__ == '__main__':
    pool = Pool(NP); x0 = np.zeros(3 * NA); J0, d0 = evalx(pool, x0, True); print('base', J0, d0, flush=True)
    es = cma.CMAEvolutionStrategy((x0 - LO) / (HI - LO), 0.15, dict(popsize=14, bounds=[0, 1], seed=5, verbose=-9)); best = (J0, x0)
    for g in range(GENS):
        X = es.ask(); F = [evalx(pool, LO + np.array(x) * (HI - LO)) for x in X]
        es.tell(X, F); i = int(np.argmin(F))
        if F[i] < best[0]: best = (F[i], LO + np.array(X[i]) * (HI - LO))
        print(g, round(min(F), 2), round(best[0], 2), flush=True); json.dump(dict(J=best[0], x=best[1].tolist()), open(OUT, 'w'))
    J, d = evalx(pool, best[1], True); print('best', J, d, np.round(best[1], 2).tolist())
