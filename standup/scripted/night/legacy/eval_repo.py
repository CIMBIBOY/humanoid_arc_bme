import sys; _AR=list(sys.argv)
exec(open('/media/satiadmin/data0/claude-tmp/claude-1000/s/271752353446/scratchpad/kneelpkg/asym.py').read().rsplit("if __name__=='__main__':",1)[0])
import importlib.util
def _load(name, path):
    spec=importlib.util.spec_from_file_location(name, path); m=importlib.util.module_from_spec(spec); sys.modules[name]=m; spec.loader.exec_module(m); return m
RF='/home/satiadmin/isaacsim/wt_standup_rollfix/standup/scripted/'
_load('balance', RF+'balance.py'); PCN=_load('player_core', RF+'player_core.py')
Player=PCN.Player; load_traj=PCN.load_traj
def run_r(p,cond,yaw,dy,kl): return rollout_asym(p,cond,yaw,dy,kl,150,PCN.Player)
if __name__=='__main__':
    src=dict(np.load(_AR[1])); src['k_roll']=np.array(float(_AR[2])); src['k_roll_d']=np.array(float(_AR[3]))
    out=_AR[4]; np.savez(out,**src); tr=PCN.load_traj(out)
    print(out.split('/')[-1],'validate',PCN.validate(tr,need_envelope=True),'bal.k_roll',PCN.Player(tr).bal.k_roll)
    N=int(_AR[5]); cs=H.conditions(int(_AR[6]),N,cal=True); CFG=[(0.0,1.0),(0.015,0.9),(0.0,0.85),(-0.015,0.9)]
    from multiprocessing import Pool
    jobs=[(out,*c,dy,kl) for dy,kl in CFG for c in cs]+[(_AR[1],*c,dy,kl) for dy,kl in CFG for c in cs]
    with Pool(22) as pp: R=pp.starmap(run_r,jobs)
    i=0
    for tag in ('WITH roll term','without (candA7)'):
        for dy,kl in CFG: summarize(f"{tag} dy {dy} kpL {kl}",R[i:i+N]); i+=N
