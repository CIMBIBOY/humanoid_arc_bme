"""CMA stage Z: arm knots in the squat / rise (8.2 ... 16.4 s) on top of a plan, COM compensation (ankle) + balancer reference delta as in build_v2.
python night/hands/cma_z.py NPROCS OUT.json GENS BASE.npz [x0.json]"""
import sys, json, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import numpy as np, cma, bk, planedit as PE, hf_lib as H, clr
from player_core import load_traj
from multiprocessing import Pool
KN = (8.2, 8.8, 9.2, 9.6, 14.6, 15.0, 15.4, 15.8, 16.4); NK = len(KN) - 2
LO1 = np.array([-0.6, -0.4, -0.8, -0.6]); HI1 = np.array([0.6, 0.6, 0.8, 0.6])
LO = np.tile(LO1, NK); HI = np.tile(HI1, NK)
JR = {0: (15, 22, 1.0), 1: (16, 23, -1.0), 2: (18, 25, 1.0), 3: (20, 27, 1.0)}
def tr_of(BASE, x, comp=True):
    X = np.asarray(x).reshape(NK, 4)
    t = PE.tvec(BASE); q = np.asarray(BASE['q_ref'], float).copy(); xs = np.array(KN)
    for k, (jl, jr, sg) in JR.items():
        d = np.interp(t, xs, np.r_[0, X[:, k], 0])
        q[:, jl] += d; q[:, jr] += sg * d
    out = dict(BASE); out['q_ref'] = q
    if comp and np.abs(X).max() > 1e-9:
        out, _ = PE.com_compensate(BASE, out, np.arange(int(8.2 / 0.02), len(q)))
        out = PE.recalib_delta(BASE, out)
    return out
def mk_jobs(n=None):
    jobs = []
    for nm, k in (('E0', 5), ('E1', 5), ('E2', 5), ('E3', 5), ('F0', 4)):
        cs, asym = bk.set_conditions(nm)
        jobs += [(c, y, asym) for c, y in cs[:k]]
    return jobs
JOBS = mk_jobs()
def one(a):
    BASE, x, (c, y, asy) = a
    tr = tr_of(BASE, x) if x is not None else BASE
    cl = clr.Clr(0.03, margin_s=0.01, t_end=16.6, keep_log=False, t_lo=8.0)
    r = bk.rollout(tr, c, y, asy, keep=False, hold=1.0, probe=cl.probe)
    cr = cl.result()
    return dict(stood=bool(r['stood']), hinge=cr['hf'] + cr['hs'], hf=cr['hf'], hs=cr['hs'])
def score(R, x):
    return np.mean([(0 if r['stood'] else 10) + 400 * r['hinge'] for r in R]) + 0.02 * np.sum(np.abs(x))
def evalx(pool, BASE, x, detail=False):
    R = pool.map(one, [(BASE, x, j) for j in JOBS]); J = score(R, x)
    if detail: return J, dict(stood=sum(r['stood'] for r in R), n=len(R), clean=sum(r['hinge'] == 0 for r in R), hs=round(float(np.mean([r['hs'] for r in R])), 5), hf=round(float(np.mean([r['hf'] for r in R])), 5))
    return J
if __name__ == '__main__':
    NP = int(sys.argv[1]); OUT = sys.argv[2]; GENS = int(sys.argv[3]); BASE = load_traj(sys.argv[4])
    x0 = np.zeros(4 * NK)
    if len(sys.argv) > 5: x0 = np.array(json.load(open(sys.argv[5]))['x'])
    pool = Pool(NP); J0, d0 = evalx(pool, BASE, x0, True); print('start', J0, d0, flush=True)
    es = cma.CMAEvolutionStrategy((x0 - LO) / (HI - LO), 0.08, dict(popsize=14, bounds=[0, 1], seed=int(time.time()) % 1000, verbose=-9)); best = (J0, x0)
    for g in range(GENS):
        X = es.ask(); F = [evalx(pool, BASE, LO + np.array(x) * (HI - LO)) for x in X]
        es.tell(X, F); i = int(np.argmin(F))
        if F[i] < best[0]: best = (F[i], LO + np.array(X[i]) * (HI - LO))
        print(g, round(min(F), 3), round(best[0], 3), time.strftime('%H:%M:%S'), flush=True); json.dump(dict(J=best[0], x=best[1].tolist()), open(OUT, 'w'))
    J, d = evalx(pool, BASE, best[1], True); print('best', J, d, np.round(best[1], 2).tolist())
