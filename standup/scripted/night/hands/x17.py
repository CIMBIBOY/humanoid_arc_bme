import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import bk, arm, numpy as np, collections, x16
from player_core import load_traj
import hf_lib as H
EV=[]
_orig=H.Monitor.substep
def _sub(self,sim,dtp):
    d,m=sim.d,self.m; n=d.ncon
    if n:
        g1,g2=d.contact.geom1[:n],d.contact.geom2[:n]; h1,h2=self.geom_hand[g1],self.geom_hand[g2]
        fl=(self.geom_floor[g1]&h2)|(self.geom_floor[g2]&h1); sc=((h1&self.geom_robot[g2])|(h2&self.geom_robot[g1]))&~fl
        for i in np.nonzero(fl|sc)[0]: EV.append((float(d.time)-0.32,'floor' if fl[i] else 'self',m.body(m.geom_bodyid[g1[i]]).name+'|'+m.body(m.geom_bodyid[g2[i]]).name))
    return _orig(self,sim,dtp)
H.Monitor.substep=_sub
if __name__=='__main__':
    tr=load_traj('traj/getup_back_v2.npz'); cs,asym=bk.set_conditions('E0'); c,y=cs[0]
    t2=x16.waist(arm.override(arm.override(tr,0,-2.0,2.0,2.3,3.0,3.6),1,0.4,2.0,2.3,3.0,3.6),0.3,2.4,2.8,3.6,4.0)
    r=bk.rollout(t2,c,y,asym,keep=False,hold=0.0,t_max=5.0)
    agg=collections.defaultdict(list)
    for t,k,p in EV: agg[(k,p)].append(t)
    for (k,p),ts in sorted(agg.items(),key=lambda kv:min(kv[1])): print(k,p,'%.2f-%.2f n=%d'%(min(ts),max(ts),len(ts)))
