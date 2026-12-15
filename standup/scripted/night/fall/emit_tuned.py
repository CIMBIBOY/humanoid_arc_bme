"""Rewrite TUNED_POSES / DEFAULT_CLASS_GAINS in ../../fall_guard.py from a guard spec json (made by fg_build.py).
usage: python emit_tuned.py spec.json"""
import sys, json, re
import numpy as np
s = json.load(open(sys.argv[1]))
P = np.round(np.array(s['poses']), 3); G = np.round(np.array(s['cfg']['class_gains']), 3)
fn = '../../fall_guard.py'
txt = open(fn).read()
new = "TUNED_POSES = [\n" + "".join("    " + json.dumps(r.tolist()) + ",\n" for r in P) + "]\nDEFAULT_CLASS_GAINS = " + json.dumps(G.tolist()) + "\n"
txt2, n = re.subn(r"TUNED_POSES = \[\n.*?\]\nDEFAULT_CLASS_GAINS = [^\n]*\n", lambda m: new, txt, count=1, flags=re.S)
assert n == 1
open(fn, 'w').write(txt2); print('rewrote', fn)
