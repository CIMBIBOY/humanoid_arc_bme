import sys,json; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted')); sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from hf_front import *
import cma_roll as R, static_gen as SG
import hf_front_plan as FP
x=np.array(json.load(open(SG.OUT+(sys.argv[2] if len(sys.argv)>2 else 'roll2.json')))['x'])
keys=R.keys_from(x)
keys5=[(t,q,g,'roll',False) for (t,q,g) in keys]
tr=FP.plan_roll(keys5)
import hf_plan as HP
print('T',tr['T'],tr['t_end'],'N1',tr['N1'])
from player_core import validate
print('validate',validate(tr,need_envelope=True))
n=int(sys.argv[1]) if len(sys.argv)>1 else 3
for (c,yaw) in conds(101,n):
    r=run_plan(tr,c,yaw,hold=2.0)
    print({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items() if isinstance(v,(float,int,bool,str)) or v is None})
