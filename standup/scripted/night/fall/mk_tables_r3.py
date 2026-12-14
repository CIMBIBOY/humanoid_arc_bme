"""Round 3 tables from mix_h3.py output(s): python mk_tables_r3.py r3_501_final.json [more.json]  (prints markdown)"""
import json, sys
import numpy as np
for fn in sys.argv[1:]:
    d = json.load(open(fn)); b = d['base']
    falls = [k for k, v in b.items() if v['fell']]
    print('\n####', fn, 'items', len(b), 'baseline falls', len(falls))
    print('| run | whole-event hands-free | post-fire hands-free | hand floor / self (n falls) | contact <= 0.05 s | mean hinge m*s | hinge-free falls | push | trip_box | trip_snag | end poses | torso F med / p90 / max N | pelvis F max N | arm F med N | induced | false alarms |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    def row(name, res):
        g = [res[k] for k in falls if 'error' not in res[k]]
        hf = lambda e: e['hands']['t_floor'] == 0 and e['hands']['t_self'] == 0
        hp = lambda e: e.get('hands_post', e['hands'])['t_floor'] <= 0 and e.get('hands_post', e['hands'])['t_self'] <= 0
        kinds = {kd: '%d/%d' % (sum(hf(res[k]) for k in falls if b[k]['kind'] == kd), sum(1 for k in falls if b[k]['kind'] == kd)) for kd in ('push', 'trip_box', 'trip_snag')}
        poses = {}
        for e in g: poses[e['pose']] = poses.get(e['pose'], 0) + 1
        tf = [e['imp_N']['torso'] for e in g]
        nonf = [k for k in res if not b[k]['fell'] and 'error' not in res[k]]
        print('| %s | %d/%d | %d/%d | %d / %d | %d | %.5f | %d | %s | %s | %s | %s | %.0f / %.0f / %.0f | %.0f | %.0f | %d | %d |' % (
            name, sum(hf(e) for e in g), len(g), sum(hp(e) for e in g), len(g), sum(1 for e in g if e['hands']['t_floor'] > 0), sum(1 for e in g if e['hands']['t_self'] > 0),
            sum(1 for e in g if e['hands']['t_floor'] + e['hands']['t_self'] <= 0.05), float(np.mean([e['clear']['h_total'] for e in g])), sum(1 for e in g if e['clear']['h_total'] == 0),
            kinds['push'], kinds['trip_box'], kinds['trip_snag'], poses, np.median(tf), np.percentile(tf, 90), max(tf), max(e['imp_N']['pelvis'] for e in g), np.median([e['imp_N']['arm'] for e in g]),
            sum(1 for k in nonf if res[k]['fell']), sum(1 for k in nonf if res[k].get('fired'))))
    for name, v in d['runs'].items():
        row(name, v['res'])
