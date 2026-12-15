"""Evaluate a fall-guard config on the fixed sets. usage: python fg_eval.py [--guard cfg.json|none] [--sets D0,D1,D2] [--out file.json] [--procs 5]"""
import sys, json, argparse; sys.path.insert(0,'.'); sys.path.insert(0,'../..')
from fg_sim import *
from fall_guard import FallGuard, default_poses
from multiprocessing import Pool
_CS={}
def conds(seed):
    if seed not in _CS: _CS[seed]=H.conditions(seed,100,cal=True)
    return _CS[seed]
cs=conds(101)
import os
SETS=json.load(open(str(HERE/os.environ.get('FG_SETS','sets.json'))))
tr=load_traj(PLAN)
KEEP=('t_floor','t_self','min_clear','f_torso','f_pelvis','f_arm','f_knee','f_hand','a_head','a_torso','a_pelvis','tau_over','tau_sat_s','ext_peak','hand_v','t_first','first_body','v_imp','end_pose','tilt_end','z_end','fell','t_fire','hand_ok','f_floor_peak')
def cond_of(item):
    a=item['asym']
    c=make_cond(conds(item.get('cseed',101))[item['i']][0],friction=a.get('friction'),dy=a.get('dy',0.0),kpL=a.get('kpL',1.0))
    if a.get('kpR'):
        r=dict(c['rand']); ks=np.asarray(r.get('kp_scale',np.ones(29)),float).copy(); ks[6:12]*=a['kpR']; r['kp_scale']=ks.tolist(); c['rand']=r
    return c
def make_guard(spec):
    if spec is None: return None
    cfg=spec.get('cfg'); poses=spec.get('poses'); 
    g=FallGuard(cfg=cfg,poses=poses,com_b=tr['com_b'][-1])
    return g
def one(args):
    item,spec,T_after=args
    g=make_guard(spec)
    r=run_episode(cond_of(item),push=(item['J']/item['dur'],item['dur'],math.radians(item['ang'])),guard=g,T_after=T_after,body=item.get('body',0))
    out={k:r.get(k) for k in KEEP}
    out['gstate']=None if g is None else g.state
    out['gdir']=None if g is None or g.direction is None else g.direction
    out['gpose']=None if g is None else g.pose
    out['greason']=None if g is None else g.reason
    out['ang']=item['ang']; out['i']=item['i']
    if r['t_first'] is not None and r['t_fire'] is not None: out['lead']=round(r['t_first']-1.0-r['t_fire'],2)
    return out
def run_set(name,spec,procs=5,T_after=4.0,pool=None):
    items=SETS[name]
    args=[(it,spec,T_after) for it in items]
    if pool is None:
        with Pool(procs) as p: return p.map(one,args)
    return pool.map(one,args)
def summarize(name,R):
    n=len(R)
    ho=sum(1 for r in R if r['hand_ok']); 
    fires=sum(1 for r in R if r['t_fire'] is not None)
    def st(k,f=np.max):
        v=[r[k] for r in R if r.get(k) is not None]; return round(float(f(v)),2) if v else None
    ends={}
    for r in R: ends[r['end_pose']]=ends.get(r['end_pose'],0)+1
    cls_ok=sum(1 for r in R if r.get('gpose') is not None and (r['gpose']==r['end_pose']))
    cls_fire=sum(1 for r in R if r.get('gpose') is not None)
    s=dict(set=name,n=n,cls_ok=cls_ok,cls_n=cls_fire,hand_ok=ho,floor_contacts=sum(1 for r in R if r['t_floor']>0),self_contacts=sum(1 for r in R if r['t_self']>0),fired=fires,
      fell=sum(1 for r in R if r['fell']),
      f_torso_med=st('f_torso',np.median),f_torso_max=st('f_torso'),a_head_med=st('a_head',np.median),a_head_max=st('a_head'),
      f_pelvis_med=st('f_pelvis',np.median),a_torso_med=st('a_torso',np.median),
      tau_sat_max=st('tau_sat_s'),ext_max=st('ext_peak'),hand_v_max=st('hand_v'),hand_v_med=st('hand_v',np.median),
      latency_med=st('t_fire',np.median),latency_max=st('t_fire'),lead_min=st('lead',np.min),ends=ends)
    return s
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--guard',default='none'); ap.add_argument('--sets',default='D0,D1,D2'); ap.add_argument('--out',default=None); ap.add_argument('--procs',type=int,default=5)
    a=ap.parse_args()
    spec=None if a.guard=='none' else json.load(open(a.guard))
    res={}
    for nm in a.sets.split(','):
        R=run_set(nm,spec,a.procs); res[nm]=R
        print(json.dumps(summarize(nm,R)))
    if a.out: json.dump(res,open(a.out,'w'))

def cls_of(ang):
    a=ang%360
    return 'fwd' if (a<45 or a>=315) else 'left' if a<135 else 'back' if a<225 else 'right'
def by_class(R):
    out={}
    for r in R:
        c=cls_of(r['ang']); o=out.setdefault(c,dict(n=0,hand_ok=0,a_head=[],f_torso=[],ends={}))
        o['n']+=1; o['hand_ok']+=int(r['hand_ok']); o['a_head'].append(r['a_head']); o['f_torso'].append(r['f_torso']); o['ends'][r['end_pose']]=o['ends'].get(r['end_pose'],0)+1
    for c,o in out.items(): o['a_head']=round(float(np.median(o['a_head'])),1); o['f_torso']=round(float(np.median(o['f_torso'])),0)
    return out
