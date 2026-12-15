"""Assemble a guard spec json from opt_*.json (best of each class)."""
import sys, json; sys.path.insert(0,'.'); sys.path.insert(0,'../..')
from fg_opt import *
def build(files, out):
    sel={}
    for cls,f in files.items():
        d=json.load(open(f)); sel[cls]=pose_of(cls,d['x'])
    spec=spec_with(sel,None); json.dump(spec,open(out,'w'),indent=1); return spec
if __name__=='__main__':
    files={}
    for a in sys.argv[2:]:
        c,f=a.split('='); files[c]=f
    build(files,sys.argv[1])
