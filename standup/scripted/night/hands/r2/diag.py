"""Hand contact diagnosis: per rollout, per body pair, the time windows of every hand contact (floor and self), by phase.
python r2/diag.py PLAN.npz [SET] [N]"""
import sys, collections
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands'))
import bk, numpy as np, mujoco, hf_lib as H
from player_core import load_traj
from multiprocessing import Pool
EV = []
_orig = H.Monitor.substep
def _sub(self, sim, dtp):
    d, m = sim.d, self.m
    n = d.ncon
    if n:
        g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
        h1, h2 = self.geom_hand[g1], self.geom_hand[g2]
        fl = (self.geom_floor[g1] & h2) | (self.geom_floor[g2] & h1)
        sc = ((h1 & self.geom_robot[g2]) | (h2 & self.geom_robot[g1])) & ~fl
        for i in np.nonzero(fl | sc)[0]:
            b1, b2 = m.body(m.geom_bodyid[g1[i]]).name, m.body(m.geom_bodyid[g2[i]]).name
            EV.append((float(d.time) - 0.32, 'floor' if fl[i] else 'self', b1 + '|' + b2))
    return _orig(self, sim, dtp)
H.Monitor.substep = _sub

def run(a):
    tr, c, y, asym = a
    EV.clear()
    r = bk.rollout(tr, c, y, asym, keep=False, hold=1.0)
    return list(EV), r['stood']

def windows(ev, gap=0.12):
    by = collections.defaultdict(list)
    for t, k, p in ev:
        by[(k, p)].append(t)
    out = []
    for (k, p), ts in by.items():
        ts = np.sort(ts); s = ts[0]; prev = ts[0]
        for t in ts[1:]:
            if t - prev > gap:
                out.append((s, prev, k, p)); s = t
            prev = t
        out.append((s, prev, k, p))
    return sorted(out)

if __name__ == '__main__':
    tr = load_traj(sys.argv[1]); name = sys.argv[2] if len(sys.argv) > 2 else 'E0'; N = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    cs, asym = bk.set_conditions(name)
    with Pool(10) as p:
        R = p.map(run, [(tr, c, y, asym) for c, y in cs[:N]])
    pn = list(tr['phase_names']) if 'phase_names' in tr else []
    ph = np.asarray(tr['phase'])
    def phase(t):
        i = min(int(t / tr['dt']), len(ph) - 1); k = int(ph[i]); return str(pn[k]) if k < len(pn) else str(k)
    agg = collections.defaultdict(list)
    for ev, st in R:
        for s, e, k, pr in windows(ev):
            agg[(k, pr.replace('_link', ''), phase(0.5 * (s + e)))].append((s, e))
    print('rollouts', len(R), 'stood', sum(s for _, s in R))
    print('%-6s %-52s %-7s %5s %6s %6s %6s' % ('kind', 'pair', 'phase', 'runs', 't_min', 't_max', 'dur_mean'))
    for (k, pr, phn), L in sorted(agg.items(), key=lambda kv: np.mean([a for a, _ in kv[1]])):
        print('%-6s %-52s %-7s %5d %6.2f %6.2f %6.2f' % (k, pr, phn, len(L), min(a for a, _ in L), max(b for _, b in L), np.mean([b - a for a, b in L])))
