"""Landing window: small arm bump (pitch, elbow, wrist pitch at 2.0 / 2.4 / 2.8 s, zero at 1.8 and 3.4 s) on top of a plan; objective = sit-up success + hand-floor time in [1.8, 3.4] + pre-lift pitch kept.
python cma_l.py NPROCS OUT.json GENS BASE.npz"""
import sys, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands'))
import numpy as np, cma, bk, planedit as PE, hf_lib as H
from player_core import load_traj
from multiprocessing import Pool
NP = int(sys.argv[1]); OUT = sys.argv[2]; GENS = int(sys.argv[3]); BASE = load_traj(sys.argv[4])
KN = (1.0, 1.3, 1.6, 1.9, 2.2, 2.6, 3.0, 3.8); NK = len(KN) - 2
cs = H.conditions(31, 12, cal=True)
E0C = H.conditions(101, 20, cal=True)
_rr = np.random.default_rng(9)
AS = [None, bk.SETS['E1']['asym'], bk.SETS['E2']['asym'], bk.SETS['E3']['asym']]
for k in (3, 6, 9): cs[k][0]['rand']['dmass'] = float(_rr.uniform(4.0, 4.6))
JOBS = [(c, y, AS[k % 4]) for k, (c, y) in enumerate(cs)] + [(E0C[i][0], E0C[i][1], a) for i in (4, 9, 13, 19, 0, 7) for a in AS]
LO = np.tile([-0.8, -0.5, -0.8], NK); HI = np.tile([0.8, 0.5, 0.8], NK)
def tr_of(x):
    X = np.asarray(x).reshape(NK, 3)
    t = PE.tvec(BASE); q = np.asarray(BASE['q_ref'], float).copy()
    xs = np.array(KN)
    for k, (jl, jr) in enumerate(((15, 22), (18, 25), (20, 27))):
        d = np.interp(t, xs, np.r_[0, X[:, k], 0])
        q[:, jl] += d; q[:, jr] += d
    out = dict(BASE); out['q_ref'] = q; return out
def one(a):
    x, (c, y, asy) = a
    r = bk.rollout(tr_of(x) if x is not None else BASE, c, y, asy, keep=True, t_max=9.3, hold=0.0)
    L = r['L']; t = np.asarray(L['t']); i0, i1, i9 = int(1.0 / .02), int(3.8 / .02), min(int(9.0 / .02), len(t) - 1)
    late = np.asarray(L['tilt'])[t > 3.5]
    return dict(sit=bool(late.max() < 45), tf=float(L['tfl'][i1] - L['tfl'][i0]) + float(L['tse'][i1] - L['tse'][i0]), pitch=float(L['pitch'][i9]))
def evalx(pool, REF, x, detail=False):
    R = pool.map(one, [(x, j) for j in JOBS])
    J = np.mean([(0 if r['sit'] else 10) + 4 * min(1, r['tf']) + 2 * min(1.0, abs(r['pitch'] - b['pitch']) / 8.0) for r, b in zip(R, REF)]) + 0.5 * np.mean([r['tf'] for r in R]) + 0.05 * np.sum(np.abs(x))
    if detail: return J, dict(sit=sum(r['sit'] for r in R), tf=[round(r['tf'], 2) for r in R])
    return J
if __name__ == '__main__':
    pool = Pool(NP); REF = pool.map(one, [(None, j) for j in JOBS]); x0 = np.zeros(3 * NK); J0, d0 = evalx(pool, REF, x0, True); print('base', J0, d0, flush=True)
    es = cma.CMAEvolutionStrategy((x0 - LO) / (HI - LO), 0.05, dict(popsize=14, bounds=[0, 1], seed=21, verbose=-9)); best = (J0, x0)
    for g in range(GENS):
        X = es.ask(); F = [evalx(pool, REF, LO + np.array(x) * (HI - LO)) for x in X]
        es.tell(X, F); i = int(np.argmin(F))
        if F[i] < best[0]: best = (F[i], LO + np.array(X[i]) * (HI - LO))
        print(g, round(min(F), 2), round(best[0], 2), flush=True); json.dump(dict(J=best[0], x=best[1].tolist()), open(OUT, 'w'))
    J, d = evalx(pool, REF, best[1], True); print('best', J, d, np.round(best[1], 2).tolist())
