"""Round 3: table from trip-loop jsons: python loop_tab.py NAME [NAME...]  (files NAME_s11/12/13.json in the scratch loop dir)"""
import json, sys, numpy as np
D = '/media/satiadmin/data0/claude-tmp/claude-1000/s/328327287729/scratchpad/night/hands-fall/loop/'
print('| spec | seed | events | falls | whole-event hands-free n/N | floor / self (n falls) | induced | saved | false alarms | fall poses | torso F med / max N | pelvis F max N | arm F med N |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
tot = {}
for name in sys.argv[1:]:
    T = dict(ev=0, fall=0, free=0, fl=0, se=0, ind=0, sav=0, fa=0, tor=[], pel=[], arm=[], poses={})
    for s in (11, 12, 13):
        try: j = json.load(open(D + '%s_s%d.json' % (name, s)))
        except Exception: continue
        evs = [e for r in j['episodes'] for e in r.get('events', []) if e.get('kind') not in ('assisted_reset',)]
        falls = [e for e in evs if e.get('fell')]
        free = sum(1 for e in falls if e['hands']['t_floor'] == 0 and e['hands']['t_self'] == 0)
        fl = sum(1 for e in falls if e['hands']['t_floor'] > 0); se = sum(1 for e in falls if e['hands']['t_self'] > 0)
        cf = [e for e in evs if 'fell_cf' in e]
        ind = sum(1 for e in cf if not e['fell_cf'] and e['fell']); sav = sum(1 for e in cf if e['fell_cf'] and not e['fell'])
        fa = sum(1 for e in evs if e.get('false_alarm'))
        poses = {}
        for e in falls: poses[e['pose']] = poses.get(e['pose'], 0) + 1
        tor = [e['imp_N']['torso'] for e in falls]; pel = [e['imp_N']['pelvis'] for e in falls]; arm = [e['imp_N']['arm'] for e in falls]
        print('| %s | %d | %d | %d | %d/%d | %d / %d | %d | %d | %d | %s | %.0f / %.0f | %.0f | %.0f |' % (name, s, len(evs), len(falls), free, len(falls), fl, se, ind, sav, fa, poses,
              np.median(tor) if tor else 0, max(tor) if tor else 0, max(pel) if pel else 0, np.median(arm) if arm else 0))
        T['ev'] += len(evs); T['fall'] += len(falls); T['free'] += free; T['fl'] += fl; T['se'] += se; T['ind'] += ind; T['sav'] += sav; T['fa'] += fa
        T['tor'] += tor; T['pel'] += pel; T['arm'] += arm
        for k, v in poses.items(): T['poses'][k] = T['poses'].get(k, 0) + v
    print('| %s | all | %d | %d | %d/%d | %d / %d | %d | %d | %d | %s | %.0f / %.0f | %.0f | %.0f |' % (name, T['ev'], T['fall'], T['free'], T['fall'], T['fl'], T['se'], T['ind'], T['sav'], T['fa'], T['poses'],
          np.median(T['tor']) if T['tor'] else 0, max(T['tor']) if T['tor'] else 0, max(T['pel']) if T['pel'] else 0, np.median(T['arm']) if T['arm'] else 0))
