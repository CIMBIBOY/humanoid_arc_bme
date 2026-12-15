"""python export.py sit.json arm.json out.npz : build the final plan (sit-up edit + arm edit + pace/stall + roll fade), save, validate, write layout copy."""
import sys,json,hashlib,re; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands'))
import numpy as np, planedit as PE, player_core as PC
from pathlib import Path
ANCH={6:(2.8,5.8,8.0),21:PE.ARM2,30:(0.8,1.2,1.6,2.0,2.4,2.8,3.5,4.5,5.6,6.5,8.0)}
def load_arm(tr,armj):
    x=np.array(json.load(open(armj))['x'])
    if len(x)==12: return PE.arm_edit(tr,x)
    return PE.arm_edit2(tr,x,anchors=ANCH[len(x)],ramp0=2.0 if len(x)==6 else 0.4)
def build(sitj,armj=None,fade=(1.0,1.8),pace=True,stall=1.0,retry=9.4,ankle=0.0,tau=60.0,pk=15.0,pd=0.06):
    d=json.load(open(sitj)); x=np.array(d['x']); tr=PE.build_sit(x[:11],tuple(x[11:15]) if d['hover'] else None)
    if armj: tr=load_arm(tr,armj)
    if ankle: tr=PE.with_ankle_pre(tr,ankle)
    if fade: tr['roll_fade_k0'],tr['roll_fade_k1']=np.float64(fade[0]),np.float64(fade[1])
    if pace: tr=PE.with_pace(tr,9.3,16.4,k=pk,dead=pd,stall_s=stall,back_t=9.0,hold_s=1.0,tau_max=tau)
    if retry: tr=PE.with_retry(tr,retry)
    return tr
if __name__=='__main__':
    # python export.py sit.json arm.json|none out.npz   -> plan + validate + layout copy with the new sha
    tr=build(sys.argv[1],None if sys.argv[2]=='none' else sys.argv[2],ankle=0.2,tau=75.0); out=sys.argv[3]
    PE.save(tr,out)
    z=PC.load_traj(out); print('validate',PC.validate(z,need_envelope=True))
    sha=hashlib.sha256(open(out,'rb').read()).hexdigest(); print('sha256',sha)
    W=Path(__file__).resolve().parents[5] / 'standup/runner'
    lay=(W/'layout_scripted_g1_candA9.yaml').read_text()
    old=re.search(r'traj_sha256: ([0-9a-f]{64})',lay).group(1)
    name=Path(out).name
    lay=lay.replace(old,sha)
    (W/('layout_scripted_g1_'+name.replace('getup_','').replace('.npz','')+'.yaml')).write_text(lay)
    print('layout written, old sha',old)
