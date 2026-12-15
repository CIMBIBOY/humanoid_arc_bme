"""Print a time table of a trial's ticks: ig_view.py DIR SEED [dt] [t0] [t1]"""
import sys, numpy as np
d, seed = sys.argv[1], sys.argv[2]
dt = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
t0 = float(sys.argv[4]) if len(sys.argv) > 4 else 0
t1 = float(sys.argv[5]) if len(sys.argv) > 5 else 1e9
z = np.load(f"{d}/s{seed}_ticks.npz", allow_pickle=True)
t = z["t"]; eff = z["eff"]
ratio = np.abs(z["tau"]) / eff[None]
J = ["lhp","lhr","lhy","lk","lap","lar","rhp","rhr","rhy","rk","rap","rar","wy","wr","wp","lsp","lsr","lsy","le","lwr","lwp","lwy","rsp","rsr","rsy","re","rwr","rwp","rwy"]
last = -1e9
for i in range(len(t)):
    if t[i] < t0 or t[i] > t1 or t[i] - last < dt - 1e-9: continue
    last = t[i]
    j = int(np.argmax(ratio[i]))
    q = z["q"][i]
    print(f"{t[i]:6.2f} {str(z['pph'][i]):10s} row {int(z['row'][i]):4d} z {z['z'][i]:.3f} tilt {z['tilt'][i]:5.1f} hz {z['hz'][i]:.3f} tau {J[j]} {ratio[i, j]:.2f} | hp {q[0]:+.2f}/{q[6]:+.2f} kn {q[3]:.2f}/{q[9]:.2f} ap {q[4]:+.2f}/{q[10]:+.2f} wp {q[14]:+.2f} sp {q[15]:+.2f}/{q[22]:+.2f}")
