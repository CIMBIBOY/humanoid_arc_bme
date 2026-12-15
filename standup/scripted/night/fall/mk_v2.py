"""mk_v2.py mix_opt_xx.json out_spec.json : classes of the CMA result replace those of the embedded v1 defaults"""
import sys, os, json
os.environ.setdefault('FG_TRAIN', 'train_pelvis.json'); sys.path.insert(0, '.')
from fg_opt import SPEC, pose_of, spec_with
d = json.load(open(sys.argv[1])); k = 0; sel = {}
for c in d['classes']:
    n = len(SPEC[c]); sel[c] = pose_of(c, d['x'][k:k + n]); k += n
json.dump(spec_with(sel, None), open(sys.argv[2], 'w')); print('wrote', sys.argv[2], 'cost', d['cost'], 'ok', d['ok'])
