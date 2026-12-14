"""traj/getup_front_v3b.npz = hands-free roll (night/front/data/roll_final.json) + getup_back_v3.npz (prone -> supine -> stand); same construction as night/front/make_front_v2b.py.
python night/hands/make_front_v3b.py [--base traj/getup_back_v3.npz] [--out getup_front_v3b] [--roll_fist]   (from standup/scripted; GR00T_WBC_DIR set)
--roll_fist: opt-in finger posture (plan key hand_q) curled during the roll (ramp 0.5 s, open again over the last 0.4 s of the roll, or kept until the back part's own curl if the base has one)."""
import sys,json,hashlib,re
from pathlib import Path
HR=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(HR)); sys.path.insert(0,str(HR/'night/front')); sys.path.insert(0,str(HR/'night/hands'))
import numpy as np
import hf_front_plan as FP, cma_roll as R
from player_core import load_traj, validate
def arg(k,d=None): return sys.argv[sys.argv.index(k)+1] if k in sys.argv else d
base=arg('--base','traj/getup_back_v3.npz'); name=arg('--out','getup_front_v3b')
src=str(HR/'night/front/data/roll_final.json')
x=np.array(json.load(open(src))['x']); keys=R.keys_from(x)
tr=FP.plan_roll([(t,q,g,'roll',False) for (t,q,g) in keys],base=base,extras=True)
if '--roll_fist' in sys.argv:
    import handq, planedit as PE0
    N1=int(tr['N1']); T=int(tr['T']); hq=np.asarray(tr['hand_q'],float).copy() if 'hand_q' in tr else np.zeros((T,14))
    tt=np.arange(N1)*0.02; w=PE0.smooth(tt,0.0,0.5)*(1.0-PE0.smooth(tt,N1*0.02-0.4,N1*0.02))
    hq[:N1]=w[:,None]*handq.curl(1.5,1.5,1.8)[None,:]; tr['hand_q']=hq
assert validate(tr,need_envelope=True)==[], validate(tr,need_envelope=True)
out=HR/('traj/'+name+'.npz')
skip={"N1","T","t_end"}
d={k:(np.array(v) if k=="phase_names" else v) for k,v in tr.items() if k not in skip and not isinstance(v,(str,type(None)))}
np.savez(out,**d)
t2=load_traj(str(out))
for k in ("q_ref","kp","kd","bal","com_b","e_ref","tilt_lim"): assert np.array_equal(np.asarray(t2[k]),np.asarray(tr[k])),k
sha=hashlib.sha256(out.read_bytes()).hexdigest()
print('saved',out,'rows',t2['T'],'t_end',round(t2['t_end'],1),'N1',tr['N1'],'hand_q','hand_q' in t2,'sha256',sha)
lp=HR.parent/('runner/layout_scripted_g1_'+name.replace('getup_','')+'.yaml')
lay=(HR.parent/'runner/layout_scripted_g1_front_v2b.yaml').read_text()      # same layout as v2b (start_pose prone, floor tilt limits), new sha
lay=re.sub(r'traj_sha256: [0-9a-f]{64}','traj_sha256: '+sha,lay)
lp.write_text(lay); print('layout written',lp)
