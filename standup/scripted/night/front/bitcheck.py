"""Round 3: bit-identical play check. python bitcheck.py REFDIR|merged PLAN.npz n [prone]  -> prints a sha256 over all commands (q, kp, kd, row, phase, abort, done) of closed-loop runs
from reset_lying (or from the prone start for prone). REFDIR = directory with the reference player_core.py + balance.py (put first on sys.path); 'merged' = this worktree."""
import sys,hashlib
HR=str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted')
ref=sys.argv[1]
sys.path.insert(0,HR); sys.path.insert(0,HR+'/night/front')
if ref!='merged': sys.path.insert(0,ref)
import numpy as np
import player_core as PC
assert (ref=='merged') == PC.__file__.startswith(HR), PC.__file__
H_=hashlib.sha256(); orig=PC.Player.step
def step(self,*a,**k):
    c=orig(self,*a,**k)
    for key in ('q','kp','kd'): H_.update(np.asarray(c[key],float).tobytes())
    H_.update(repr((c['row'],c['phase'],c['abort'],c['done'])).encode()); return c
PC.Player.step=step
from hf_front import *
plan=sys.argv[2]; n=int(sys.argv[3]); prone=len(sys.argv)>4 and sys.argv[4]=='prone'
tr=PC.load_traj(plan); res=[]
for (c,yaw) in conds(101,n):
    if prone: r=run_plan(tr,c,yaw,hold=2.0)
    else: r=H.run(tr,c,yaw,hold=2.0)
    res.append(bool(r.get('stood',r.get('ok'))))
print(plan.split('/')[-1],ref.split('/')[-1],'stood',sum(res),'/',n,'sha',H_.hexdigest()[:20])
