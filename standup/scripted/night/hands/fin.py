"""full evaluation of a back plan: python night/hands/fin.py PLAN NPROCS SETS [out.json]
per set: stood, ok (stood + no fall + t_floor == 0 + t_self == 0), falls, contact times, min clearance (floor / robot, t <= 17 s i.e. before the final stance), hinge."""
import sys, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import bk, numpy as np, clr
from player_core import load_traj
from multiprocessing import Pool
bk.SETS['U0'] = dict(seed=303, asym=None); bk.SETS['U1'] = dict(seed=303, asym=dict(dy=0.02, kpL=0.95)); bk.SETS['U2'] = dict(seed=404, asym=dict(dy=-0.015, kpR=0.9, friction=0.6))
bk.SETS['N0'] = dict(seed=606, asym=None); bk.SETS['N1'] = dict(seed=606, asym=dict(dy=0.015, kpL=0.88, friction=0.6))     # fresh sets (never used for tuning), added after the freeze


def job(a):
    tr, c, y, asym = a
    cl = clr.Clr(0.03, margin_s=0.01, t_end=17.0, keep_log=False)
    r = bk.rollout(tr, c, y, asym, keep=True, hold=3.0, probe=cl.probe)
    L = r.pop('L'); i = min(10, len(L['tfl']) - 1)           # first 0.2 s = start pose (joint-noise overlap of wrist/hip links exists at t=0 in some draws)
    r['tf_late'] = float(L['tfl'][-1] - L['tfl'][i]); r['ts_late'] = float(L['tse'][-1] - L['tse'][i])
    r['ok_late'] = bool(r['stood'] and not r['fall'] and r['tf_late'] == 0 and r['ts_late'] == 0)
    r.update(cl.result()); return r
def summarize(R):
    return dict(stood=sum(r['stood'] for r in R), ok=sum(r['ok'] for r in R), ok_late=sum(r['ok_late'] for r in R), no_fall=sum(not r['fall'] for r in R), falls=sum(r['fall'] for r in R), n=len(R),
                tf_mean=float(np.mean([r['t_floor'] for r in R])), tf_max=float(max(r['t_floor'] for r in R)), ts_mean=float(np.mean([r['t_self'] for r in R])), ts_max=float(max(r['t_self'] for r in R)),
                nf=sum(r['t_floor'] > 0 for r in R), ns=sum(r['t_self'] > 0 for r in R), dmin_f=float(min(r['dmin_f'] for r in R)), dmin_s=float(min(r['dmin_s'] for r in R)),
                hf=float(np.mean([r['hf'] for r in R])), hs=float(np.mean([r['hs'] for r in R])), retries=sum(r.get('retries', 0) for r in R), bad=[i for i, r in enumerate(R) if not r['ok']])
def fmt(n, s):
    return ('%s stood %d/%d ok %d/%d (ok after 0.2 s: %d) falls %d | hand-floor runs %d (mean %.2f max %.2f s) hand-self runs %d (mean %.3f max %.2f s) | min clear floor %.3f robot %.3f | hinge f %.4f s %.4f | retries %d'
            % (n, s['stood'], s['n'], s['ok'], s['n'], s['ok_late'], s['falls'], s['nf'], s['tf_mean'], s['tf_max'], s['ns'], s['ts_mean'], s['ts_max'], s['dmin_f'], s['dmin_s'], s['hf'], s['hs'], s['retries']))
if __name__ == '__main__':
    tr = load_traj(sys.argv[1]); NP = int(sys.argv[2]); out = {}
    pool = Pool(NP)
    for n in sys.argv[3].split(','):
        cs, asym = bk.set_conditions(n)
        R = pool.map(job, [(tr, c, y, asym) for c, y in cs])
        out[n] = summarize(R); print(fmt(n, out[n]), 'bad', out[n]['bad'], flush=True)
    if len(sys.argv) > 4: json.dump(out, open(sys.argv[4], 'w'))
