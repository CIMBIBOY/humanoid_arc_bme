"""Round 2: CMA-ES of reflex classes on the trip-loop fall mix (post-fire hand contact + impact). usage: python mix_opt.py s b --gens 12 --pop 16 --out mix_opt_sb.json"""
import sys, os, json, time, argparse
os.environ.setdefault('FG_TRAIN', 'train_pelvis.json')
sys.path.insert(0, '.')
import numpy as np, cma
import mix_h as M
from fg_opt import SPEC, pose_of, spec_with
INIT = {'f': 'j1_f.json', 'fl': 'j2_fl.json', 'b': 'opt_b_v3.json', 's': 'j2_s.json', 'bl': 'opt_bl2.json'}
def cost(ev, base):
    hp = ev['hands_post']; t = hp['t_floor'] + hp['t_self']
    f = ev['imp_N']
    c = 20.0 * (t > 0) + 8.0 * min(t, 2.0) + 1.5 * f['torso'] / 4000 + 1.0 * f['pelvis'] / 4000 + 0.5 * f['arm'] / 4000 + 0.5 * f['hand'] / 1000
    if ev.get('gpose') not in ('supine', 'prone') or ev['pose'] != ev.get('gpose'): c += 2.0
    return c
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('classes', nargs='+'); ap.add_argument('--gens', type=int, default=12); ap.add_argument('--pop', type=int, default=16)
    ap.add_argument('--sigma', type=float, default=0.1); ap.add_argument('--seed', type=int, default=301); ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--procs', type=int, default=5); ap.add_argument('--out', default='mix_opt.json'); ap.add_argument('--extra', nargs='*', default=[]); ap.add_argument('--init', nargs='*', default=[])
    a = ap.parse_args(); cl = a.classes
    lo = np.concatenate([[s[1] for s in SPEC[c]] for c in cl]); hi = np.concatenate([[s[2] for s in SPEC[c]] for c in cl])
    files = a.init or [INIT[c] for c in cl]
    x0 = np.concatenate([json.load(open(f))['x'] for f in files]); u0 = np.clip((x0 - lo) / (hi - lo), 0.02, 0.98)
    Mx = M.Mix(a.seed, a.n, a.procs, extra=[tuple(int(v) for v in e.split(':')) for e in a.extra])
    keys = [k for k, v in Mx.base.items() if v['fell']]
    print('classes', cl, 'fall items', len(keys), flush=True)
    def evaluate(x):
        sel = {}; k = 0
        for c in cl:
            n = len(SPEC[c]); sel[c] = pose_of(c, x[k:k + n]); k += n
        res = Mx.run(spec_with(sel, None), keys)
        cs = [cost(res[k_], Mx.base[k_]) if 'error' not in res[k_] else 30.0 for k_ in keys]
        ok = sum(1 for k_ in keys if 'error' not in res[k_] and res[k_]['hands_post']['t_floor'] + res[k_]['hands_post']['t_self'] == 0)
        return float(np.mean(cs)), ok
    f0, ok0 = evaluate(x0); print('init cost', round(f0, 3), 'post-fire hand-free', ok0, '/', len(keys), flush=True)
    es = cma.CMAEvolutionStrategy(u0, a.sigma, {'bounds': [0, 1], 'popsize': a.pop, 'seed': 1, 'verbose': -9})
    best = (f0, x0.tolist(), ok0)
    for gen in range(a.gens):
        t0 = time.time(); X = es.ask(); F = []; O = []
        for u in X:
            f, ok = evaluate(lo + u * (hi - lo)); F.append(f); O.append(ok)
        es.tell(X, F); k = int(np.argmin(F))
        if F[k] < best[0]: best = (F[k], (lo + X[k] * (hi - lo)).tolist(), O[k])
        print(f'gen {gen} best {F[k]:.3f} ok {O[k]}/{len(keys)} mean {np.mean(F):.3f} overall {best[0]:.3f} ({time.time()-t0:.0f}s)', flush=True)
        json.dump({'x': best[1], 'cost': best[0], 'ok': best[2], 'classes': cl, 'gen': gen}, open(a.out, 'w'))
    Mx.close()
