"""CMA over the seated-phase arm trajectory (landing 1.9 s ... before the squat 9.8 s) with the clearance hinge.
python night/hands/cma_h.py NPROCS OUT.json GENS BASE.npz [x0.json] [--comp]"""
import sys, json, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import numpy as np, cma, bk, planedit as PE, hf_lib as H, clr, comp, arm
from player_core import load_traj
from multiprocessing import Pool
KN = (1.7, 1.9, 2.2, 2.5, 2.8, 3.3, 4.0, 5.0, 6.2); NK = len(KN) - 2
NJ = 5
LO1 = np.array([-1.5, -0.7, -1.0, -1.0, -0.5]); HI1 = np.array([1.8, 1.0, 1.5, 1.0, 0.4])
LO = np.tile(LO1, NK); HI = np.tile(HI1, NK)
JR = {0: (15, 22, 1.0), 1: (16, 23, -1.0), 2: (18, 25, 1.0), 3: (20, 27, 1.0), 4: (14, 14, 0.0)}
USE_COMP = '--comp' in sys.argv
def tr_of(BASE, x, use_comp=USE_COMP):
    X = np.asarray(x).reshape(NK, NJ)
    t = PE.tvec(BASE); q = np.asarray(BASE['q_ref'], float).copy(); xs = np.array(KN)
    for k, (jl, jr, sg) in JR.items():
        d = np.interp(t, xs, np.r_[0, X[:, k], 0])
        q[:, jl] += d
        if jr != jl: q[:, jr] += sg * d
    q[:, 14] = np.clip(q[:, 14], -0.5, 0.5)
    out = dict(BASE); out['q_ref'] = q
    if use_comp:
        rows = np.arange(int(2.6 / 0.02), int(6.4 / 0.02))
        out, cs = comp.waist_compensate(BASE, out, rows)
        out['q_ref'][:, 14] = np.clip(out['q_ref'][:, 14], -0.5, 0.5)
    return out
def mk_jobs():
    cs = H.conditions(31, 12, cal=True); E0C = H.conditions(101, 20, cal=True)
    _rr = np.random.default_rng(9)
    AS = [None, bk.SETS['E1']['asym'], bk.SETS['E2']['asym'], bk.SETS['E3']['asym']]
    for k in (3, 6, 9): cs[k][0]['rand']['dmass'] = float(_rr.uniform(4.0, 4.6))
    return [(c, y, AS[k % 4]) for k, (c, y) in enumerate(cs)] + [(E0C[i][0], E0C[i][1], a) for i in (4, 9, 13, 19, 0, 7) for a in AS]
JOBS = mk_jobs()
def one(a):
    BASE, x, (c, y, asy) = a
    tr = tr_of(BASE, x) if x is not None else BASE
    cl = clr.Clr(0.03, margin_s=0.01, t_end=6.1, keep_log=False, t_lo=1.8)
    r = bk.rollout(tr, c, y, asy, keep=True, t_max=6.1, hold=0.0, probe=cl.probe)
    L = r['L']; t = np.asarray(L['t']); i9 = min(int(5.9 / .02), len(t) - 1)
    late = np.asarray(L['tilt'])[t > 3.5]
    cr = cl.result()
    return dict(sit=bool(len(late) and late.max() < 45), tf=float(r['t_floor'] + r['t_self']), hinge=cr['hf'] + cr['hs'], hf=cr['hf'], hs=cr['hs'], pitch=float(L['pitch'][i9]))
def score(R, REF, x):
    J = np.mean([(0 if r['sit'] else 10) + 6 * min(1.0, r['tf'] / 0.1) + 6 * min(1.0, r['tf']) + 80 * r['hinge'] + 2 * min(1.0, abs(r['pitch'] - b['pitch']) / 8.0) for r, b in zip(R, REF)]) + 0.02 * np.sum(np.abs(x))
    return J
def evalx(pool, BASE, REF, x, detail=False):
    R = pool.map(one, [(BASE, x, j) for j in JOBS])
    J = score(R, REF, x)
    if detail: return J, dict(sit=sum(r['sit'] for r in R), n=len(R), tf0=sum(r['tf'] == 0 for r in R), hf=round(float(np.mean([r['hf'] for r in R])), 4), hs=round(float(np.mean([r['hs'] for r in R])), 4), tfm=round(float(np.mean([r['tf'] for r in R])), 3))
    return J
if __name__ == '__main__':
    NP = int(sys.argv[1]); OUT = sys.argv[2]; GENS = int(sys.argv[3]); BASE = load_traj(sys.argv[4])
    x0 = np.zeros(NJ * NK)
    if len(sys.argv) > 5 and sys.argv[5].endswith('.json'): x0 = np.array(json.load(open(sys.argv[5]))['x'])
    pool = Pool(NP); REF = pool.map(one, [(BASE, None, j) for j in JOBS])
    print('REF', dict(sit=sum(r['sit'] for r in REF), tf0=sum(r['tf'] == 0 for r in REF), hf=np.mean([r['hf'] for r in REF]), hs=np.mean([r['hs'] for r in REF])), flush=True)
    J0, d0 = evalx(pool, BASE, REF, x0, True); print('start', J0, d0, flush=True)
    es = cma.CMAEvolutionStrategy((x0 - LO) / (HI - LO), 0.06, dict(popsize=16, bounds=[0, 1], seed=int(time.time()) % 1000, verbose=-9)); best = (J0, x0)
    for g in range(GENS):
        X = es.ask(); F = [evalx(pool, BASE, REF, LO + np.array(x) * (HI - LO)) for x in X]
        es.tell(X, F); i = int(np.argmin(F))
        if F[i] < best[0]: best = (F[i], LO + np.array(X[i]) * (HI - LO))
        print(g, round(min(F), 3), round(best[0], 3), time.strftime('%H:%M:%S'), flush=True); json.dump(dict(J=best[0], x=best[1].tolist()), open(OUT, 'w'))
    J, d = evalx(pool, BASE, REF, best[1], True); print('best', J, d, np.round(best[1], 2).tolist())
