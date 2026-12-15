import sys; sys.path.insert(0,'.'); sys.path.insert(0,'../..')
from fg_eval import *
for k in (1,3,5,0,7):
    it=SETS['D0'][k]; g=make_guard({'cfg':{}})
    r=run_episode(cond_of(it),push=(it['J']/it['dur'],it['dur'],math.radians(it['ang'])),guard=g)
    rig=r['rig']
    print(k,round(it['ang']),g.pose,'floor',r['t_floor'],'self',r['t_self'],rig.mon.self_pairs,{n:round(v) for n,v in rig.contact_log.items() if any(s in n for s in ('hand','wrist'))})
