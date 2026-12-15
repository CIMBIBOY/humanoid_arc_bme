"""Round 3: traj/getup_front_v2b.npz = hands-free roll (roll_final.json) + getup_back_v1.npz (pace/stall/retry/hover/roll-fade features, row keys shifted by the roll length).
python night/front/make_front_v1b.py [ROLL.json]   (from standup/scripted; GR00T_WBC_DIR set). Writes the layout copy with the sha pinned."""
import sys,json,hashlib,re
from pathlib import Path
HR=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(HR)); sys.path.insert(0,str(HR/'night/front'))
import numpy as np
import hf_front_plan as FP, cma_roll as R
from player_core import load_traj, validate
src=sys.argv[1] if len(sys.argv)>1 else str(HR/'night/front/data/roll_final.json')
x=np.array(json.load(open(src))['x']); keys=R.keys_from(x)
tr=FP.plan_roll([(t,q,g,'roll',False) for (t,q,g) in keys],base="traj/getup_back_v2.npz",extras=True)
assert validate(tr,need_envelope=True)==[], validate(tr,need_envelope=True)
out=HR/'traj/getup_front_v2b.npz'
skip={"N1","T","t_end"}
d={k:(np.array(v) if k=="phase_names" else v) for k,v in tr.items() if k not in skip and not isinstance(v,(str,type(None)))}
np.savez(out,**d)
t2=load_traj(str(out))
for k in ("q_ref","kp","kd","bal","com_b","e_ref","tilt_lim"): assert np.array_equal(np.asarray(t2[k]),np.asarray(tr[k])),k
sha=hashlib.sha256(out.read_bytes()).hexdigest()
print('saved',out,'rows',t2['T'],'t_end',round(t2['t_end'],1),'N1',tr['N1'],'sha256',sha)
print({k:t2[k] for k in t2 if k in ("retry_row","retry_max","retry_restart_row","hover_row0","hover_row1","pace_row0","pace_row1","pace_back_row","k_roll","roll_fade_k0")})
lp=HR.parent/'runner/layout_scripted_g1_front_v2b.yaml'
src_l=HR.parent/'runner/layout_scripted_g1_front_v1.yaml'
if not lp.exists():
    lay=(HR.parent/'runner/layout_scripted_g1_back_v1.yaml').read_text()
else: lay=lp.read_text()
lay=re.sub(r'traj_sha256: [0-9a-f]{64}','traj_sha256: '+sha,lay)
lp.write_text(lay); print('layout written',lp)
