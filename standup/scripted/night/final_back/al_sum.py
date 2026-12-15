"""Summarise ig_sim runs: result + lift-window (plan rows 460-520) hip tau / hip err / arm err, and arm-leg contact events.  Usage: al_sum.py RUNDIR [RUNDIR..]"""
import sys, json, numpy as np, collections
for d in sys.argv[1:]:
    r = json.load(open(d + "/result.json")); print(d.split("/")[-1], "stood", r["stood"], "/", r["n"])
    for t in r["trials"]:
        s = t["seed"]; k = np.load(f"{d}/s{s}_ticks.npz", allow_pickle=True)
        row = k["row"]; m = (row >= 460) & (row <= 540)
        ev = k["ev"]; kinds = collections.Counter(); steps = collections.defaultdict(set); frc = collections.defaultdict(float)
        for e in ev:
            kinds[e[3]] += 1
        al = [e for e in ev if e[3] == "arm_leg"]
        err = k["q"] - k["qc"]; tm = np.abs(k["tau_meas"])
        if m.sum() == 0: print(" seed", s, t["verdict"], t["runner_phase"], "no lift rows"); continue
        hp = max(tm[m][:, 0].max(), tm[m][:, 6].max()); he = max(np.abs(err[m][:, 0]).max(), np.abs(err[m][:, 6]).max())
        sp = max(np.abs(err[m][:, 15]).max(), np.abs(err[m][:, 22]).max()); sr = max(np.abs(err[m][:, 16]).max(), np.abs(err[m][:, 23]).max())
        pairs = collections.Counter((e[1].split("/")[-1], e[2].split("/")[-1]) for e in al)
        print(f" seed {s} {'STOOD' if t['result'] and 'STOOD' in str(t['result']) else str(t['result'])[:12]} ph={t['runner_phase']} z={t['end_z']} retries={t['retries']} pace={t['pace_retries']} | lift hipP tau max {hp:.0f} Nm err {he:.2f} | armP err {sp:.2f} armR err {sr:.2f} | arm_leg evs {len(al)} {dict(pairs.most_common(3))} | hand_other {t['hand_other']} hand_self {t['hand_self']}")
