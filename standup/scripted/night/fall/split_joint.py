"""split_joint.py joint.json out_prefix -> out_prefix_<class>.json for every class of the joint run"""
import sys, json
sys.path.insert(0, '.')
from fg_opt import SPEC
d = json.load(open(sys.argv[1])); k = 0
for c in d['classes']:
    n = len(SPEC[c]); json.dump({'x': d['x'][k:k + n], 'names': [s[0] for s in SPEC[c]]}, open(f'{sys.argv[2]}_{c}.json', 'w')); k += n
