"""Stage S: arm offsets for sit-up landing / tuck (t 1.0 .. 8.5 s). Objective = sit-up success + hand contacts + keep the pre-lift state of the baseline
(pelvis pitch and COM error e_x at 9.0 s equal to v1's in the same condition = COM-preserving in the sense that matters for the lift).
python cma_s.py NPROCS OUT.json GENS"""
import sys, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands')); sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands/tools'))
import numpy as np, cma, bk, planedit as PE, hf_lib as H
from player_core import load_traj
from multiprocessing import Pool
NP = int(sys.argv[1]); OUT = sys.argv[2]; GENS = int(sys.argv[3])
BASE = load_traj(str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/traj/getup_back_v1.npz'))
KN = (0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.6, 3.5, 5.0, 6.5, 8.5); NA = len(KN) - 1
cs = H.conditions(31, 12, cal=True) + H.conditions(77, 12, cal=True)
_rr = np.random.default_rng(9)
AS = [None, bk.SETS['E1']['asym'], bk.SETS['E2']['asym'], bk.SETS['E3']['asym']]
for k in (3, 6, 9, 13, 16, 19, 22): cs[k][0]['rand']['dmass'] = float(_rr.uniform(4.0, 4.6))
JOBS = [(c, y, AS[k % 4]) for k, (c, y) in enumerate(cs)]
NP4 = 4
LO = np.tile([-1.4, -0.2, -0.8, -1.0], NA); HI = np.tile([1.0, 1.0, 1.0, 1.0], NA)
LO[:16] = [-0.1, -0.2, -0.8, -1.0] * 4; HI[:16] = [0.8, 1.0, 1.0, 1.0] * 4      # swing-up knots (0.5-1.2 s): arms may only be held LESS far back
def tr_of(x): return PE.arm_edit4(BASE, np.asarray(x).reshape(NA, 4), anchors=KN, ramp0=0.2)
def one(a):
    x, (c, y, asy) = a
    r = bk.rollout(tr_of(x) if x is not None else BASE, c, y, asy, keep=True, t_max=9.3, hold=0.0)
    L = r['L']; t = np.asarray(L['t']); i = int(9.0 / 0.02)
    late = np.asarray(L['tilt'])[t > 3.5]
    sit = (late.max() < 45) if len(late) else False
    return dict(sit=bool(sit), tf=r['t_floor'], ts=r['t_self'], pitch=float(L['pitch'][i]) if len(t) > i else 99.0, z=float(L['z'][min(i, len(t) - 1)]))
def ref(pool):
    return pool.map(one, [(None, j) for j in JOBS])
def evalx(pool, REF, x, detail=False):
    R = pool.map(one, [(x, j) for j in JOBS])
    J = 0.0; ns = 0; tf = []; ts = []; dp = []
    for r, b in zip(R, REF):
        d = abs(r['pitch'] - b['pitch'])
        J += (0 if r['sit'] else 10) + 3 * min(1, r['tf']) + 3 * min(1, r['ts']) + 2 * min(1.0, d / 8.0)
        ns += r['sit']; tf.append(r['tf']); ts.append(r['ts']); dp.append(d)
    J = J / len(R) + 0.3 * np.mean(np.array(tf) + np.array(ts)) + 0.02 * np.sum(np.abs(x))
    if detail: return J, dict(sit=ns, tf=np.round(tf, 2).tolist(), ts=np.round(ts, 2).tolist(), dpitch=np.round(dp, 0).tolist())
    return J
if __name__ == '__main__':
    pool = Pool(NP); REF = ref(pool); print('ref sit', sum(r['sit'] for r in REF), 'pitch9', [round(r['pitch']) for r in REF], flush=True)
    x0 = np.zeros(4 * NA)
    if len(sys.argv) > 4:
        xi = np.array(json.load(open(sys.argv[4]))['x'])
        x0 = np.clip(xi if len(xi) == 4 * NA else np.hstack([xi.reshape(NA, 3), np.zeros((NA, 1))]).ravel(), LO, HI)
    J0, d0 = evalx(pool, REF, x0, True); print('base', J0, d0, flush=True)
    es = cma.CMAEvolutionStrategy((x0 - LO) / (HI - LO), 0.05, dict(popsize=16, bounds=[0, 1], seed=5, verbose=-9)); best = (J0, x0)
    for g in range(GENS):
        X = es.ask(); F = [evalx(pool, REF, LO + np.array(x) * (HI - LO)) for x in X]
        es.tell(X, F); i = int(np.argmin(F))
        if F[i] < best[0]: best = (F[i], LO + np.array(X[i]) * (HI - LO))
        print(g, round(min(F), 2), round(best[0], 2), flush=True); json.dump(dict(J=best[0], x=best[1].tolist()), open(OUT, 'w'))
    J, d = evalx(pool, REF, best[1], True); print('best', J, d, np.round(best[1], 2).tolist())
