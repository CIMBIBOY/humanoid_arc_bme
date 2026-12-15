"""trace.py LOG.npz [row0 step]: pitch / heights / chosen joints of a runner log from the plan row row0 on (POLICY start = row 0)."""
import numpy as np, json, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/swap'))
from swap_metrics import pr
np.set_printoptions(precision=2, suppress=True, linewidth=220)
d = np.load(sys.argv[1], allow_pickle=True); ph = json.loads(str(d['meta']))['phases']; t = d['t']; p, r, tl = pr(d['quat'])
r0 = int(sys.argv[2]) if len(sys.argv) > 2 else 850; st = int(sys.argv[3]) if len(sys.argv) > 3 else 10
i0 = int(np.argmax(d['phase'] == ph.index('POLICY')))
print(len(t), [ph[i] for i in np.unique(d['phase'])], json.loads(str(d['meta']))['events'][-4:])
for k in range(i0 + r0, len(t), st):
    print(k - i0, 'pitch %.1f roll %.1f h %.3f' % (p[k], r[k], d['height'][k]), 'q', d['q'][k][[0, 3, 4, 14]], 'cmd', d['q_cmd'][k][[0, 3, 4, 14]], 'kp', d['kp_cmd'][k][[0, 4]])
