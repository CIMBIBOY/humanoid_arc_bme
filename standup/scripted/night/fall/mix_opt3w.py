"""Round 3: CMA of a wrist bias per class group (6 parameters: wrist roll / pitch offset added to all poses of f+fl, s, bl+b; right arm mirrored).
Targets the dominant remaining failure: hands / wrist_yaw links grazing the floor when the forearm lands. python mix_opt3w.py --base spec3_after_fl.json --out spec3_w.json"""
import sys, os, json, time, argparse, copy
os.environ.setdefault('FG_TRAIN', 'train_pelvis.json')
sys.path.insert(0, '.')
import numpy as np, cma
import mix_h3 as M3
from mix_opt3 import cost

GROUPS = [[0, 1, 7], [2, 6], [3, 4, 5]]
def apply_bias(base, b):
    sp = copy.deepcopy(base)
    for gi, idxs in enumerate(GROUPS):
        dwr, dwp = b[2 * gi], b[2 * gi + 1]
        for i in idxs:
            q = np.asarray(sp['poses'][i], float)
            q[19] += dwr; q[26] -= dwr; q[20] += dwp; q[27] += dwp
            sp['poses'][i] = q.tolist()
    return sp

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--base', default='spec3_after_fl.json'); ap.add_argument('--gens', type=int, default=14); ap.add_argument('--pop', type=int, default=12)
    ap.add_argument('--sigma', type=float, default=0.2); ap.add_argument('--procs', type=int, default=5); ap.add_argument('--out', default='spec3_w.json'); ap.add_argument('--rng', type=float, default=0.7)
    a = ap.parse_args()
    base = json.load(open(a.base))
    Mx = M3.Mix3(301, 200, a.procs, extra=[(401, 150)], drop_nonfalls=True)
    keys = [k for k, v in Mx.base.items() if v['fell']]
    print('training falls', len(keys), flush=True)
    def ev(b):
        res = Mx.run(apply_bias(base, b), keys)
        cs = [cost(res[k]) if 'error' not in res[k] else 40.0 for k in keys]
        ok = sum(1 for k in keys if 'error' not in res[k] and res[k]['hands']['t_floor'] + res[k]['hands']['t_self'] == 0)
        return float(np.mean(cs)), ok, float(np.mean([res[k]['clear']['h_total'] for k in keys if 'error' not in res[k]]))
    f0, ok0, h0 = ev(np.zeros(6)); print('init', round(f0, 3), ok0, '/', len(keys), 'hinge', round(h0, 5), flush=True)
    R = a.rng; es = cma.CMAEvolutionStrategy(np.full(6, 0.5), a.sigma, {'bounds': [0, 1], 'popsize': a.pop, 'seed': 5, 'verbose': -9})
    best = (f0, np.zeros(6).tolist(), ok0)
    for gen in range(a.gens):
        t0 = time.time(); X = es.ask(); F = []; O = []
        for u in X:
            f, ok, hh = ev((np.array(u) - 0.5) * 2 * R); F.append(f); O.append(ok)
        es.tell(X, F); k = int(np.argmin(F))
        if F[k] < best[0]:
            best = (F[k], ((np.array(X[k]) - 0.5) * 2 * R).tolist(), O[k]); json.dump(apply_bias(base, np.array(best[1])), open(a.out, 'w')); json.dump(best[1], open(a.out + '.b.json', 'w'))
        print(f'gen {gen} best {F[k]:.3f} ok {O[k]}/{len(keys)} mean {np.mean(F):.3f} overall {best[0]:.3f} ok_best {best[2]} bias {np.round(best[1],2).tolist()} ({time.time()-t0:.0f}s)', flush=True)
    Mx.close()
