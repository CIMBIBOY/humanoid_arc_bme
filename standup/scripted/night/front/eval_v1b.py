"""Round 3: python eval_v1b.py PLAN.npz [sets] [n] [procs]  -> stood / fall / hand contacts split at the roll length (N1 = rows before the back plan), P0/P1/P2 (see REPORT)."""
import sys,json,time; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted')); sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from hf_front import *
from multiprocessing import Pool
from player_core import load_traj
OUT=(__import__('os').environ['ARC_SCRATCH_DIR'] + '/night/front/')
def one(a):
    plan,S,i,c,yaw,N1=a; tr=load_traj(plan); kw={}
    rng=np.random.default_rng(1000*(1+['P0','P1','P2'].index(S))+i)
    if S=='P1':
        c=dict(c); r=dict(c['rand']); r['friction']=float(rng.uniform(0.6,1.0)); c['rand']=r; kw['arm_var']=0.3
    if S=='P2':
        kw['dy']=0.015*(1 if i%2==0 else -1); kw['kpL']=0.9
    r=run_plan(tr,c,yaw,hold=2.0,split_tick=N1,**kw)
    for k in ('sim','tau_vec','heat_vec','L'): r.pop(k,None)
    return r
if __name__=='__main__':
    plan=sys.argv[1]; sets=(sys.argv[2] if len(sys.argv)>2 else 'P0,P1,P2').split(','); n=int(sys.argv[3]) if len(sys.argv)>3 else 20; npr=int(sys.argv[4]) if len(sys.argv)>4 else 4; seed=int(sys.argv[5]) if len(sys.argv)>5 else 101
    tr=load_traj(plan); N1=int(tr['retry_restart_row']) if 'retry_restart_row' in tr else 353
    cs=conds(seed,n); pool=Pool(npr); res={}; tag=plan.split('/')[-1].replace('.npz','')
    for S in sets:
        t0=time.time(); rs=pool.map(one,[(plan,S,i,c,y,N1) for i,(c,y) in enumerate(cs)]); res[S]=rs
        stood=[r['stood'] for r in rs]; falls=[bool(r['fall'] or r['abort']) for r in rs]
        strict=[r['stood'] and r['liftoff_s']<=2.0 and r['tf_roll']==0 and r['ts_roll']==0 and r['tf_back']==0 and r['ts_back']==0 for r in rs]
        med=lambda k: sorted(r[k] for r in rs)[len(rs)//2]
        print(S,'stood %d/%d'%(sum(stood),n),'falls/aborts %d'%sum(falls),'(aborts %d)'%sum(1 for r in rs if r['abort']),'| roll part hand-floor>0 %d hand-self>0 %d (max %.2f/%.2f s)'%(
            sum(1 for r in rs if r['tf_roll']>0),sum(1 for r in rs if r['ts_roll']>0),max(r['tf_roll'] for r in rs),max(r['ts_roll'] for r in rs)),
            '| back part hand-floor>0 %d hand-self>0 %d (max %.2f/%.2f s, median %.2f/%.2f)'%(sum(1 for r in rs if r['tf_back']>0),sum(1 for r in rs if r['ts_back']>0),max(r['tf_back'] for r in rs),max(r['ts_back'] for r in rs),med('tf_back'),med('ts_back')),
            '| strict hand-free stood %d'%sum(strict),'| liftoff max %.2f'%max(r['liftoff_s'] for r in rs),'retries tot %d/%d (plan/pace)'%(sum(r['retries'] for r in rs),sum(r['pace_retries'] for r in rs)),
            'tau_peak %.2f heat_max %.2f'%(max(r['tau_peak'] for r in rs),max(r['heat_max'] for r in rs)),'(%.0fs)'%(time.time()-t0),flush=True)
        for i,r in enumerate(rs):
            if not r['stood']: print('   notstood',i,r['abort'],'z %.2f tilt %.0f gx %.2f retries %d/%d'%(r['z_end'],r['tilt_end'],r['gx_end'],r['retries'],r['pace_retries']),'tf/ts roll %.2f/%.2f back %.2f/%.2f'%(r['tf_roll'],r['ts_roll'],r['tf_back'],r['ts_back']))
    json.dump(res,open(OUT+'evalv1b_%s_s%d.json'%(tag,seed),'w'),default=lambda o: float(o) if hasattr(o,'__float__') else str(o))
