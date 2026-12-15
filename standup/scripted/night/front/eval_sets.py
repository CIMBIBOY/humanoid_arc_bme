"""F4 evaluation: python eval_sets.py PLAN.npz|roll:JSON [sets=P0,P1,P2] [n=20] [mode=full|roll]
roll-only success = supine at the end (gx_end < -0.8), no abort, hand contact (after lift-off) 0. full success = stood + hand contact 0."""
import sys,json,time; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted')); sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from hf_front import *
from multiprocessing import Pool
import hf_front_plan as FP
OUT=(__import__('os').environ['ARC_SCRATCH_DIR'] + '/night/front/')
def build(spec,mode):
    if spec.startswith('roll:'):
        import cma_roll as R
        x=np.array(json.load(open(OUT+spec[5:]))['x']); keys=R.keys_from(x); keys5=[(t,q,g,'roll',False) for (t,q,g) in keys]
        if mode=='roll':
            from make_traj import traj_dict
            from gsim import PRONE_ANGLES
            import hf_plan as HP
            tr=traj_dict(keys5,HP.BAL,np.array(PRONE_ANGLES,float)); tr['tilt_lim']=np.full(tr['T'],180.0); return tr
        return FP.plan_roll(keys5)
    if spec.startswith('f2e:') or spec.startswith('f2r:'):    # f2e:<tri_entry json name> / f2r:<rock json name>
        import cma_tri as CT, cma_rock as CR
        from static_gen import OUT as SO
        j=json.load(open(SO+spec[4:]+'.json'))
        return CT.plan(np.array(j['x'])) if spec.startswith('f2e:') else CR.plan(np.array(j['x']),j['pre'])
    if spec.startswith('f2:'):           # round 2: f2:tri / f2:path[:dt]
        import front2 as F2
        from make_traj import traj_dict
        from gsim import PRONE_ANGLES
        import hf_plan as HP
        a=spec.split(':'); keys5=(F2.keys_tri()[0] if a[1]=='tri' else F2.keys_path(dt=float(a[2]) if len(a)>2 else 1.2)[0])
        tr=traj_dict(keys5,HP.BAL,np.array(PRONE_ANGLES,float)); tr['tilt_lim']=np.full(tr['T'],180.0); return tr
    if spec.startswith('chain:') or spec.startswith('chainr:'):        # prone -> kneel chain (stage JSONs), partial plan: ends upright on both knees (hold with the Player's end-of-plan balancer)
        import chain as CH
        from make_traj import traj_dict
        from gsim import PRONE_ANGLES
        import hf_plan as HP
        keys5=[(t,q,g,p,False) for (t,q,g,p,b) in CH.chain_keys(spec.split(':')[1].split(','))]
        tr=traj_dict(keys5,HP.BAL,np.array(PRONE_ANGLES,float)); tr['tilt_lim']=np.full(tr['T'],180.0); return tr
    from player_core import load_traj
    return load_traj(spec)
def one(a):
    spec,mode,S,i,c,yaw=a
    tr=build(spec,mode)
    kw=dict(hold=0.0 if mode in ('tri','hk','up','unl') else 2.0)
    c=json.loads(json.dumps(c,default=lambda o: o.tolist() if hasattr(o,'tolist') else float(o))) if False else c
    rng=np.random.default_rng(1000*(1+['P0','P1','P2'].index(S))+i)
    if S=='P1':
        c=dict(c); r=dict(c['rand']); r['friction']=float(rng.uniform(0.6,1.0)); c['rand']=r; kw['arm_var']=0.3
    if S=='P2':
        kw['dy']=0.015*(1 if i%2==0 else -1); kw['kpL']=0.9
    r=run_plan(tr,c,yaw,**kw)
    if mode in ('tri','hk','up','unl'):
        from pose_lab import contacts
        import tripod as TR
        sm=r['sim']; r['con']=contacts(sm); r['geom']=[float(v) for v in TR.geom(sm)]; r['pz']=float(sm.pelvis_z()); r['ptilt']=float(sm.tilt_deg())
        r['elb']=bool(any('elbow' in k or 'shoulder_yaw' in k for k in r['con'])); r['dz']=0.0
    r.pop('sim',None); r.pop('tau_vec',None); r.pop('heat_vec',None); r.pop('L',None)
    return r
if __name__=='__main__':
    spec=sys.argv[1]; sets=(sys.argv[2] if len(sys.argv)>2 else 'P0,P1,P2').split(','); n=int(sys.argv[3]) if len(sys.argv)>3 else 20; mode=sys.argv[4] if len(sys.argv)>4 else 'full'
    cs=conds(101,n); pool=Pool(6); res={}
    for S in sets:
        t0=time.time(); rs=pool.map(one,[(spec,mode,S,i,c,y) for i,(c,y) in enumerate(cs)])
        res[S]=rs
        def tri_ok(r):
            c=r['con']; return (r['abort'] is None and c.get('floor:left_ankle_roll_link',0)>=2 and 'floor:right_knee_link' in c and r['elb'] and abs(r['geom'][4])<0.4 and r['liftoff_s']<=2.0 and r['tf_getup']==0 and r['ts_getup']==0)
        def hk_ok(r):
            c=r['con']; bad=[k for k in c if not any(h in k for h in ('left_ankle_roll','right_knee','right_ankle_roll'))]
            return (r['abort'] is None and not bad and c.get('floor:left_ankle_roll_link',0)>=2 and 'floor:right_knee_link' in c and r['pz']>0.42 and r['ptilt']<25 and r['liftoff_s']<=2.0 and r['tf_getup']==0 and r['ts_getup']==0)
        def unl_ok(r):
            c=r['con']; bad=[k for k in c if not any(h in k for h in ('left_ankle_roll','right_knee','right_ankle_roll','right_hip_pitch'))]
            return (r['abort'] is None and not bad and c.get('floor:left_ankle_roll_link',0)>=4 and 'floor:right_knee_link' in c and r['liftoff_s']<=2.0 and r['tf_getup']==0 and r['ts_getup']==0)
        def hk_ok(r): return unl_ok(r) and r['ptilt']<25 and r['pz']>0.25
        if mode=='tri': ok=[tri_ok(r) for r in rs]
        elif mode=='unl': ok=[unl_ok(r) for r in rs]
        elif mode=='hk': ok=[hk_ok(r) for r in rs]
        elif mode=='kneel': ok=[ (r['abort'] is None and 0.33<r['z_end']<0.6 and r['tilt_end']<40 and r['liftoff_s']<=2.0 and r['tf_getup']==0 and r['ts_getup']==0) for r in rs]
        elif mode=='roll': ok=[ (r['abort'] is None and r['gx_end']<-0.8 and r['liftoff_s']<=2.0 and r['tf_getup']==0 and r['ts_getup']==0) for r in rs]
        else: ok=[ (r['stood'] and r['liftoff_s']<=2.0 and r['tf_getup']==0 and r['ts_getup']==0) for r in rs]
        sup=[ (r['abort'] is None and r['gx_end']<-0.8) for r in rs]
        print(S,'pass %d/%d'%(sum(ok),n),'supine/stood-state %d/%d'%(sum(sup),n) if mode=='roll' else ('kneeling(z 0.33-0.6, tilt<40) %d/%d'%(sum(1 for r in rs if r['abort'] is None and 0.33<r['z_end']<0.6 and r['tilt_end']<40),n) if mode=='kneel' else 'state-only n/a' if mode in ('tri','hk','unl') else 'stood %d/%d'%(sum(r['stood'] for r in rs),n)),
              'aborts',sum(1 for r in rs if r['abort']),'hand floor>0',sum(1 for r in rs if r['tf_getup']>0),'hand self>0',sum(1 for r in rs if r['ts_getup']>0),
              'liftoff_s max %.2f'%max(r['liftoff_s'] for r in rs),'min_clear %.3f'%min(r['min_clear'] for r in rs),'tau_peak %.2f'%max(r['tau_peak'] for r in rs),'heat_max %.2f'%max(r['heat_max'] for r in rs),'(%.0fs)'%(time.time()-t0),flush=True)
        for i,r in enumerate(rs):
            if not ok[i]: print('   fail',i,r['abort'],'gx %.2f z %.2f tf %.2f ts %.2f'%(r['gx_end'],r['z_end'],r['tf_getup'],r['ts_getup']))
    json.dump(res,open(OUT+'eval_%s_%s.json'%(spec.replace(':','_').replace('/','_'),mode),'w'),default=lambda o: float(o) if hasattr(o,'__float__') else str(o))
