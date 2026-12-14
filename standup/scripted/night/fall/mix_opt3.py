"""Round 3: joint CMA-ES of the reflex classes on the trip-loop fall mix (stand posture 0.2,0.65,0.6), objective = whole-event hand contact + signed-distance
clearance hinge (fg_clear) + impact terms. Starts from a spec json (default final_spec_v2.json); writes the best spec after every improvement.
  python mix_opt3.py --classes f fl s bl b --seed 301 --n 200 --extra 401:100 --gens 30 --pop 24 --procs 8 --out spec3_wip.json
"""
import sys, os, json, time, argparse, copy
os.environ.setdefault('FG_TRAIN', 'train_pelvis.json')
sys.path.insert(0, '.')
import numpy as np, cma
import mix_h3 as M3
from fg_opt import SPEC, pose_of, CIDX, MIRR
from fall_guard import mirror_pose

def x_of(cls, spec):
    q = np.asarray(spec['poses'][CIDX[cls]], float); g = spec['cfg']['class_gains'][CIDX[cls]]
    d = {}
    if cls in ('f', 'b'):
        d.update(hip_p=q[0], knee=q[3], ank_p=q[4], waist_p=q[14], sh_p=q[15], sh_r=q[16], sh_y=q[17], el=q[18], wr=q[19], wp=q[20])
    else:
        d.update(hip_p=q[0], hip_r=q[1], knee=q[3], ank_p=q[4], waist_r=q[13], waist_p=q[14], Lsp=q[15], Lsr=q[16], Lsy=q[17], Lel=q[18], Lwr=q[19], Lwp=q[20],
                 Rsp=q[22], Rsr=-q[23], Rsy=-q[24], Rel=q[25], Rwr=-q[26], Rwp=q[27])
    d.update(kp_leg=g[0], kp_leg_land=g[1], kp_arm=g[2], land_tilt=g[3])
    return np.array([d[s[0]] for s in SPEC[cls]], float)

def spec_from(base, sel, cfg_over=None):
    sp = copy.deepcopy(base)
    for cls, (p, g) in sel.items():
        i = CIDX[cls]; sp['poses'][i] = p.tolist(); sp['cfg']['class_gains'][i] = list(map(float, g))
        if cls in MIRR:
            sp['poses'][MIRR[cls]] = mirror_pose(p).tolist(); sp['cfg']['class_gains'][MIRR[cls]] = list(map(float, g))
    if cfg_over: sp['cfg'].update(cfg_over)
    return sp

def cost(ev):
    h = ev['hands']; t = h['t_floor'] + h['t_self']
    f = ev['imp_N']; c = ev['clear']['h_total']
    cs = 30.0 * (t > 0) + 10.0 * min(t, 1.5) + 60.0 * c + 1.5 * f['torso'] / 4000 + 1.0 * f['pelvis'] / 4000 + 0.5 * f['arm'] / 4000 + 0.5 * f['hand'] / 1000
    if ev.get('gpose') not in ('supine', 'prone') or ev['pose'] != ev.get('gpose'): cs += 2.0
    if ev['pose'] not in ('supine', 'prone'): cs += 3.0       # lying on the side
    return cs

AXES = {'f': [0.0], 'fl': [45.0, -45.0], 's': [90.0, -90.0], 'bl': [135.0, -135.0], 'b': [180.0]}
def angd(a, b): return abs((a - b + 180.0) % 360.0 - 180.0)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--plan', default='fl,s,f,bl,b'); ap.add_argument('--gens', type=int, default=30); ap.add_argument('--pop', type=int, default=16)
    ap.add_argument('--sigma', type=float, default=0.12); ap.add_argument('--seed', type=int, default=301); ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--procs', type=int, default=8); ap.add_argument('--out', default='spec3_wip.json'); ap.add_argument('--extra', nargs='*', default=[])
    ap.add_argument('--base', default='final_spec_v2.json'); ap.add_argument('--cfg', default='{}'); ap.add_argument('--sector', type=float, default=35.0)
    ap.add_argument('--passes', type=int, default=1)
    a = ap.parse_args()
    base = json.load(open(a.base)); cfg_over = json.loads(a.cfg); base = spec_from(base, {}, cfg_over)
    Mx = M3.Mix3(a.seed, a.n, a.procs, extra=[tuple(int(v) for v in e.split(':')) for e in a.extra], drop_nonfalls=True)
    allk = [k for k, v in Mx.base.items() if v['fell']]
    print('training falls', len(allk), flush=True)
    r0 = Mx.run(base, allk)
    gd = {k: r0[k].get('gdir') for k in allk if 'error' not in r0[k]}
    def sect(cl): return [k for k in allk if gd.get(k) is not None and min(angd(gd[k], x) for x in AXES[cl]) <= a.sector]
    def evalset(spec, keys):
        res = Mx.run(spec, keys)
        cs = [cost(res[k_]) if 'error' not in res[k_] else 40.0 for k_ in keys]
        ok = sum(1 for k_ in keys if 'error' not in res[k_] and res[k_]['hands']['t_floor'] + res[k_]['hands']['t_self'] == 0)
        hh = float(np.mean([res[k_]['clear']['h_total'] for k_ in keys if 'error' not in res[k_]]))
        return float(np.mean(cs)), ok, hh
    f_all, ok_all, h_all = evalset(base, allk)
    print('init all: cost', round(f_all, 3), 'hands-free', ok_all, '/', len(allk), 'hinge', round(h_all, 5), flush=True)
    for ps in range(a.passes):
      for cl in a.plan.split(','):
        cls = cl.split('+')
        keys = sorted(set(k for c in cls for k in sect(c)))
        lo = np.concatenate([[s[1] for s in SPEC[c]] for c in cls]); hi = np.concatenate([[s[2] for s in SPEC[c]] for c in cls])
        x0 = np.concatenate([x_of(c, base) for c in cls]); u0 = np.clip((x0 - lo) / (hi - lo), 0.02, 0.98)
        def build(x, base=base, cls=cls):
            sel = {}; k = 0
            for c in cls:
                n = len(SPEC[c]); sel[c] = pose_of(c, x[k:k + n]); k += n
            return spec_from(base, sel)
        f0, ok0, h0 = evalset(base, keys)
        print(f'[pass {ps}] class {cl}: {len(keys)} items, init cost {f0:.3f} hands-free {ok0}/{len(keys)} hinge {h0:.5f}', flush=True)
        es = cma.CMAEvolutionStrategy(u0, a.sigma, {'bounds': [0, 1], 'popsize': a.pop, 'seed': 3 + ps, 'verbose': -9})
        best = (f0, x0.tolist(), ok0)
        for gen in range(a.gens):
            t0 = time.time(); X = es.ask(); F = []; O = []
            for u in X:
                f, ok, hh = evalset(build(lo + u * (hi - lo)), keys); F.append(f); O.append(ok)
            es.tell(X, F); k = int(np.argmin(F))
            if F[k] < best[0]:
                best = (F[k], (lo + X[k] * (hi - lo)).tolist(), O[k]); json.dump(build(np.array(best[1])), open(a.out + '.partial.json', 'w'))
            print(f'  {cl} gen {gen} best {F[k]:.3f} ok {O[k]}/{len(keys)} mean {np.mean(F):.3f} overall {best[0]:.3f} ok_best {best[2]} ({time.time()-t0:.0f}s)', flush=True)
        cand = build(np.array(best[1]))
        f1, ok1, h1 = evalset(cand, allk)
        print(f'[pass {ps}] class {cl} done: sector cost {f0:.3f} -> {best[0]:.3f}; ALL training falls cost {f_all:.3f} -> {f1:.3f}, hands-free {ok_all} -> {ok1}, hinge {h_all:.5f} -> {h1:.5f}', flush=True)
        if f1 < f_all:
            base, f_all, ok_all, h_all = cand, f1, ok1, h1
            json.dump(base, open(a.out, 'w'))
            print('  accepted', flush=True)
        else:
            print('  rejected (worse on all training falls)', flush=True)
    json.dump(base, open(a.out, 'w'))
    Mx.close()
