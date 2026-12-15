import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from chain import *
import hf_plan as HP
from make_traj import traj_dict
stages=sys.argv[1].split(',')
keys5=chain_keys(stages)
keys5=[(t,q,g,p,False) for (t,q,g,p,b) in keys5]
tr=traj_dict(keys5,HP.BAL,HP.Q_LIE0)
tr['tilt_lim']=np.full(tr['T'],180.0)
print('T',tr['T'],tr['t_end'])
for (c,yaw) in conds(101,3):
    r=run_plan(tr,c,yaw,hold=1.0,log=False)
    print({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items() if isinstance(v,(float,int,bool,str)) or v is None})
