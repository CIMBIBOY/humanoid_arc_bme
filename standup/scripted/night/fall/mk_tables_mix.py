"""markdown table of mix runs: python mk_tables_mix.py label=file.json ..."""
import sys, json, numpy as np
def row(lab, f):
    D = json.load(open(f)); R, B = D['res'], D['base']
    F = [k for k in R if B[k]['fell'] and 'error' not in R[k]]; nf = [k for k in R if not B[k]['fell'] and 'error' not in R[k]]
    g = lambda k: R[k]; ok = lambda e: e['hands']['t_floor'] == 0 and e['hands']['t_self'] == 0
    okp = lambda e: e['hands_post']['t_floor'] == 0 and e['hands_post']['t_self'] == 0
    t = np.array([g(k)['imp_N']['torso'] for k in F]); p = np.array([g(k)['imp_N']['pelvis'] for k in F]); a = np.array([g(k)['imp_N']['arm'] for k in F])
    n = len(F)
    guard = lab != 'baseline'
    return (f"| {lab} | {n} | {sum(ok(g(k)) for k in F)}/{n} | {sum(okp(g(k)) for k in F) if guard else '-'}{'/'+str(n) if guard else ''} | "
            f"{sum(1 for k in F if g(k)['hands']['t_floor']>0)} / {sum(1 for k in F if g(k)['hands']['t_self']>0)} | {sum(1 for k in F if g(k)['hands']['t_floor']+g(k)['hands']['t_self']<=0.05)} | "
            f"{np.median(t):.0f} / {np.percentile(t,90):.0f} / {t.max():.0f} | {np.median(p):.0f} / {p.max():.0f} | {np.median(a):.0f} / {np.percentile(a,90):.0f} | "
            f"{sum(1 for k in nf if g(k)['fell'])} / {sum(1 for k in nf if g(k).get('fired'))} of {len(nf)} |")
print("| run | falls (baseline fell) | hand-free whole event | hand-free after the fire | hand floor / self (n falls) | total hand contact <= 0.05 s | torso F median / p90 / max N | pelvis F median / max N | arm F median / p90 N | non-fall events: induced falls / fires of n |")
print("|---|---|---|---|---|---|---|---|---|---|")
for a in sys.argv[1:]:
    lab, f = a.split('='); print(row(lab, f))
