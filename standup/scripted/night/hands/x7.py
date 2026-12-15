import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import bk, arm, numpy as np, clr
from player_core import load_traj
tr=load_traj('traj/getup_back_v2.npz'); cs,asym=bk.set_conditions('E0'); c,y=cs[0]
cl=clr.Clr(0.03,margin_s=0.01,t_lo=1.9)
def run(t2,tag):
    cl.__init__(0.03,margin_s=0.01,t_lo=1.9)
    r=bk.rollout(t2,c,y,asym,keep=True,hold=0.0,probe=cl.probe,t_max=3.2); L=r['L']
    print(tag,'tf',r['t_floor'],'ts',r['t_self'])
    for t,df,ds in cl.log:
        if 2.1<=t<=2.9 and int(round(t*50))%3==0:
            i=int(round(t/0.02)); q=L['q'][i]
            fl={k[6:]:round(v,3) for k,v in ds.items() if k.startswith('floor|')}
            print(' t %.2f tilt %2.0f dfloor %.3f armq %s cmd %s'%(t,L['tilt'][i],df,np.round(q[15:21],2),np.round(t2['q_ref'][i,15:21],2)),'min bodies',sorted(fl.items(),key=lambda kv:kv[1])[:2])
run(tr,'base')
run(arm.offset(tr,0,-0.3,2.0,2.2,2.9,3.2),'dpitch-0.3')
