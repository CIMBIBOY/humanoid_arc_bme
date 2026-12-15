"""Build traj/getup_front_v1.npz (fallback face-down plan: hands-free roll prone -> supine, then candA9) and the pinned layout.
python night/front/make_front_v1.py ROLL.json   (from standup/scripted; GR00T_WBC_DIR set)"""
import sys,json,hashlib,re
from pathlib import Path
HR=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(HR)); sys.path.insert(0,str(HR/'night/front'))
import numpy as np
import hf_front_plan as FP, cma_roll as R
from player_core import load_traj, validate
src=sys.argv[1]
x=np.array(json.load(open(src))['x']); keys=R.keys_from(x)
tr=FP.plan_roll([(t,q,g,'roll',False) for (t,q,g) in keys])
assert validate(tr,need_envelope=True)==[], validate(tr,need_envelope=True)
out=HR/'traj/getup_front_v1.npz'
keep=["q_ref","kp","kd","bal","com_b","e_ref","phase","phase_names","tilt_lim","dt","kx","kv","ky","kvy","max_shift","hip_k","retry_row","retry_max"]
d={k:(np.array(tr[k]) if k=="phase_names" else tr[k]) for k in keep}
np.savez(out,**d)
t2=load_traj(str(out))
for k in ("q_ref","kp","kd","bal","com_b","e_ref","tilt_lim"): assert np.array_equal(np.asarray(t2[k]),np.asarray(tr[k])),k
sha=hashlib.sha256(out.read_bytes()).hexdigest()
print('saved',out,'rows',t2['T'],'t_end',round(t2['t_end'],1),'N1',tr['N1'],'sha256',sha)
lp=HR.parent/'runner/layout_scripted_g1_front_v1.yaml'
lay=(lp if lp.exists() else HR.parent/'runner/layout_scripted_g1_candA9.yaml').read_text()      # an existing front layout keeps its hand edits, only the hash changes
lay=re.sub(r'traj_sha256: [0-9a-f]{64}','traj_sha256: '+sha,lay)
open(HR/'night/front/data/roll_used.json','w').write(json.dumps({'x':x.tolist(),'src':src,'sha256':sha}))
lp.write_text(lay)
print('layout hash updated' if 'start_pose: prone' in lay else 'layout written from the candA9 template: add scripted.start_pose: prone, floor_tilt_max_deg 165, header')
