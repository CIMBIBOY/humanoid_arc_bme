"""Write the tuned poses/gains/roll into fall_guard.py as defaults. usage: python fg_emit.py spec.json [roll.json]"""
import sys, json, re
import numpy as np
spec=json.load(open(sys.argv[1])); roll=json.load(open(sys.argv[2])) if len(sys.argv)>2 else None
P=spec['poses']; G=spec['cfg']['class_gains']
def fmt(v): return '[' + ', '.join('%.3f'%x if abs(x)>5e-4 else '0.0' for x in v) + ']'
txt="def default_poses():\n    \"\"\"Tuned reflex poses (CMA-ES over randomised pushes, night/fall/fg_opt.py): forward, left, backward, right; right = mirror of left.\"\"\"\n    return [np.array(p, float) for p in (\n"
for p in P: txt+="        "+fmt(p)+",\n"
txt+="    )]\n\n\nDEFAULT_CLASS_GAINS = ["+', '.join(fmt(g) for g in G)+"]   # kp_leg, kp_leg_land, kp_arm, land_tilt per class\n"
if roll: txt+="DEFAULT_ROLL_STAGES = "+json.dumps([[round(d,3),[round(x,3) for x in p]] for d,p in roll])+"\n"
else: txt+="DEFAULT_ROLL_STAGES = None\n"
s=open('../../fall_guard.py').read()
a=s.index("# class poses: 0 forward"); b=s.index("CLASS_DIR = ")
hdr="# class poses: 0 forward, 1 left, 2 backward, 3 right (direction = heading-frame angle 0, 90, 180, 270 deg)\n"
s=s[:a]+hdr+txt+"\n\n"+s[b:]
open('../../fall_guard.py','w').write(s)
print('written')
