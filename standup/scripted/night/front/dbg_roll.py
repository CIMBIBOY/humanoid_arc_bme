import sys,json; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted')); sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from hf_front import *
import cma_roll as R, static_gen as SG
import hf_front_plan as FP
x=np.array(json.load(open(SG.OUT+(sys.argv[2] if len(sys.argv)>2 else 'roll2.json')))['x'])
keys=R.keys_from(x); keys5=[(t,q,g,'roll',False) for (t,q,g) in keys]
tr=FP.plan_roll(keys5)
print([ (round(k[0],2)) for k in keys5], 'N1',tr['N1'])
c,yaw=conds(101,1)[0]
r=run_plan(tr,c,yaw,hold=2.0,log=True)
print(r['abort'],r['stood'],r['z_end'])
L=r['L'] if 'L' in r else None
for i in range(0,len(L['z']),25):
    print('%.1f row %d %s z %.2f tilt %.0f gx %.2f'%(i*0.02,L['row'][i],tr['phase_names'][int(tr['phase'][L['row'][i]])],L['z'][i],L['tilt'][i],L['gx'][i]))
