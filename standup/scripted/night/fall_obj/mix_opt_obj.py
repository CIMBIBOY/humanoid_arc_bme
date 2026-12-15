"""CMA-ES of the RIGHT-arm part (22..28) of the reflex poses per direction class, with the held object: objective = hands-free AND object-free
(+ the round-3 cost terms + head acceleration). The right arm of each class is free (no mirror constraint); everything else stays as in the base spec.
  python mix_opt_obj.py --base ../fall/final_spec_v3.json --plan 0,1,7,2,6,3,5,4 --seed 301 --n 200 --extra 401:150 --gens 12 --pop 14 --procs 10 --out spec_obj_wip.json
"""
import sys, os, json, time, argparse, copy
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import objlib as O
import numpy as np, cma
import mix_h as M
import mix_h3 as M3
M.build_item = O.build_item_obj

CLASS_ANGLE = {0: [0.0], 1: [45.0], 7: [-45.0], 2: [90.0], 6: [-90.0], 3: [135.0], 5: [-135.0], 4: [180.0]}
def angd(a, b): return abs((a - b + 180.0) % 360.0 - 180.0)
RA = slice(22, 29)

def cost(ev, w_obj=1.0, w_head=1.0):
    h = ev['hands']; t = h['t_floor'] + h['t_self']; to = h.get('t_obj', 0.0)
    f = ev['imp_N']; c = ev['clear']['h_total']
    cs = 30.0 * (t > 0) + 10.0 * min(t, 1.5) + 60.0 * c + 1.5 * f['torso'] / 4000 + 1.0 * f['pelvis'] / 4000 + 0.5 * f['arm'] / 4000 + 0.5 * f['hand'] / 1000
    cs += w_obj * (30.0 * (to > 0) + 10.0 * min(to, 1.5)) + w_head * h.get('a_head', 0.0) / 30.0
    if ev.get('gpose') not in ('supine', 'prone') or ev['pose'] != ev.get('gpose'): cs += 2.0
    if ev['pose'] not in ('supine', 'prone'): cs += 3.0
    return cs

def free_both(ev): return ev['hands']['t_floor'] + ev['hands']['t_self'] == 0 and ev['hands'].get('t_obj', 0.0) == 0

def with_right(base, ci, vec):
    sp = copy.deepcopy(base); p = np.array(sp['poses'][ci], float); p[RA] = vec; sp['poses'][ci] = p.tolist(); return sp

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--base', default=os.path.join(HERE, '..', 'fall', 'final_spec_v3.json')); ap.add_argument('--plan', default='0,1,7,2,6,3,5,4')
    ap.add_argument('--gens', type=int, default=12); ap.add_argument('--pop', type=int, default=14); ap.add_argument('--sigma', type=float, default=0.12)
    ap.add_argument('--seed', type=int, default=301); ap.add_argument('--n', type=int, default=200); ap.add_argument('--extra', nargs='*', default=['401:150'])
    ap.add_argument('--procs', type=int, default=10); ap.add_argument('--out', default='spec_obj_wip.json'); ap.add_argument('--sector', type=float, default=35.0)
    ap.add_argument('--passes', type=int, default=1)
    a = ap.parse_args()
    base = json.load(open(a.base))
    from gsim import JOINTS
    import numpy as _n
    from player_core import JOINT_RANGE
    lo7 = JOINT_RANGE[22:29, 0] + 0.03; hi7 = JOINT_RANGE[22:29, 1] - 0.03
    Mx = M3.Mix3(a.seed, a.n, a.procs, extra=[tuple(int(v) for v in e.split(':')) for e in a.extra], drop_nonfalls=True)
    allk = [k for k, v in Mx.base.items() if v['fell']]
    print('training falls', len(allk), flush=True)
    r0 = Mx.run(base, allk)
    gd = {k: r0[k].get('gdir') for k in allk if 'error' not in r0[k]}
    def evalset(spec, keys):
        res = Mx.run(spec, keys)
        cs = [cost(res[k_]) if 'error' not in res[k_] else 60.0 for k_ in keys]
        ok = sum(1 for k_ in keys if 'error' not in res[k_] and free_both(res[k_]))
        return float(np.mean(cs)), ok
    f_all, ok_all = evalset(base, allk)
    print('init all: cost', round(f_all, 3), 'hands+object free', ok_all, '/', len(allk), flush=True)
    for ps in range(a.passes):
      for cl in [int(c) for c in a.plan.split(',')]:
        keys = sorted(k for k in allk if gd.get(k) is not None and min(angd(gd[k], x) for x in CLASS_ANGLE[cl]) <= a.sector)
        if len(keys) < 4:
            print('class', cl, 'too few items', len(keys)); continue
        x0 = np.array(base['poses'][cl], float)[RA]; u0 = np.clip((x0 - lo7) / (hi7 - lo7), 0.02, 0.98)
        f0, ok0 = evalset(base, keys)
        print(f'[pass {ps}] class {cl}: {len(keys)} items, init cost {f0:.3f} both-free {ok0}/{len(keys)}', flush=True)
        es = cma.CMAEvolutionStrategy(u0, a.sigma, {'bounds': [0, 1], 'popsize': a.pop, 'seed': 5 + ps + cl, 'verbose': -9})
        best = (f0, x0.tolist(), ok0)
        for gen in range(a.gens):
            t0 = time.time(); X = es.ask(); F = []; O_ = []
            for u in X:
                f, ok = evalset(with_right(base, cl, lo7 + u * (hi7 - lo7)), keys); F.append(f); O_.append(ok)
            es.tell(X, F); k = int(np.argmin(F))
            if F[k] < best[0]:
                best = (F[k], (lo7 + X[k] * (hi7 - lo7)).tolist(), O_[k]); json.dump(with_right(base, cl, np.array(best[1])), open(a.out + '.partial.json', 'w'))
            print(f'  cls {cl} gen {gen} best {F[k]:.3f} ok {O_[k]}/{len(keys)} mean {np.mean(F):.3f} overall {best[0]:.3f} ({time.time()-t0:.0f}s)', flush=True)
        cand = with_right(base, cl, np.array(best[1]))
        f1, ok1 = evalset(cand, allk)
        print(f'[pass {ps}] class {cl} done: sector cost {f0:.3f} -> {best[0]:.3f}; ALL training cost {f_all:.3f} -> {f1:.3f}, both-free {ok_all} -> {ok1}', flush=True)
        if f1 < f_all:
            base, f_all, ok_all = cand, f1, ok1; json.dump(base, open(a.out, 'w')); print('  accepted', flush=True)
        else:
            print('  rejected', flush=True)
    json.dump(base, open(a.out, 'w'))
    Mx.close()
