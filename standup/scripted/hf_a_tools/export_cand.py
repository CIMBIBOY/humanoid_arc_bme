import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[3] / 'standup/scripted')); sys.path.insert(0,'.')
import numpy as np, json, hashlib
from multiprocessing import Pool
import try3, hf_lib as H, hf_plan as HP, player_core as PC
out=sys.argv[1]
tr=HP.plan(try3.keys(seg=1.0)); HP.save(tr,out)
z=PC.load_traj(out); print('validate',PC.validate(z,need_envelope=True),'rows',z['T'],'dur',z['t_end'],'N1',tr['N1'])
print('sha256',hashlib.sha256(open(out,'rb').read()).hexdigest())
cp=np.abs(np.diff(z['q_ref'],axis=0)).max(0)*50; print('peak ref rate rad/s per joint',np.round(cp,1)); print('max',cp.max(),'arm max',cp[15:].max())
def f(ci):
    r=H.run(tr,*ci,log=True); m=r['mon']; L=r.pop('L'); r.pop('mon')
    zz=np.array(L['z']); tl=np.array(L['tilt'])
    r['zmax_before_end']=float(zz.max()); r['tilt_end']=float(tl[-1]); r['tilt_rate_last1s']=float(np.abs(np.diff(tl[-50:])).max()/0.02) if len(tl)>50 else 0.0
    r['t_fail']=len(zz)*0.02
    r['z_at_fail']=float(zz[-1]); r['t90_arm']=[round(float(v),2) for v in m.t90[15:29]]; r['heat_arm']=[round(float(v),2) for v in m.heat[15:29]]
    r['sp']=r.pop('self_pairs')
    return r
if __name__=="__main__":
    cs=H.conditions(7,20,cal=True)
    with Pool(6) as p: R=p.map(f,cs)
    json.dump(R,open('cand_A_eval.json','w'),default=str)
    ok=[r for r in R if r['ok']]; print('stood',len(ok),'/20 gate',sum(r['gate_ok'] for r in R))
    for i,r in enumerate(R):
        if not r['ok']: print('FAIL',i,'abort',(r['abort'] or '')[:40],'t',round(r['t_fail'],1),'zmax',round(r['zmax_before_end'],2),'z_end',round(r['z_at_fail'],2),'tilt_end',round(r['tilt_end']),'tilt_rate_max_last1s',round(r['tilt_rate_last1s']))
    print('hand floor s max',max(r['t_floor'] for r in R),'peak N max',max(r['f_floor_peak'] for r in R),'hand-body s max',max(r['t_self'] for r in R),'clr<3cm s max',max(r['t_clear'] for r in R),'min clr',min(r['min_clear'] for r in R))
    print('t90 per arm motor max over runs',np.round(np.max([r['t90_arm'] for r in R],0),2))
    print('heat per arm motor max',np.round(np.max([r['heat_arm'] for r in R],0),2),'vr',max(r['vr_max'] for r in R),'wrist lim',max(r['wrist_lim_max'] for r in R))
