"""hf.py RUNDIR SEED [win] : hand-floor force per window (plan time) per link, Dex3 only"""
import numpy as np, sys, collections
d, s = sys.argv[1], sys.argv[2]; win = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
z = np.load(f"{d}/s{s}_ticks.npz", allow_pickle=True); tp = float(z["tp"]); n = z["n"]; t = z["t"] - tp
ev = [e for e in z["ev"] if len(e) > 4 and e[3] == "floor" and e[4] == e[4]]
acc = collections.defaultdict(dict)
for e in ev:
    ti = float(np.interp(e[0], n, t)); w = int(ti // win)
    k = e[1]
    acc[w].setdefault(k, {}).setdefault(e[0], 0.0); acc[w][k][e[0]] += e[4]
for w in sorted(acc):
    if w * win < 0 or w * win > 31: continue
    print(f"{w*win:5.1f}s", "  ".join(f"{k}:{max(v.values()):.0f}" for k, v in sorted(acc[w].items(), key=lambda kv: -max(kv[1].values()))[:4]))
