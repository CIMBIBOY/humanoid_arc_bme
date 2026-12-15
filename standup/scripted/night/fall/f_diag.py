import sys; sys.path.insert(0,'.')
from fg_opt import *
v=[s[3] for s in SPEC['f']]; v[4:8]=[-2.0,1.2,1.2,0.0]
p,g=pose_of('f',v); spec=spec_with({'f':(p,g)},None); json.dump(spec,open('gf1.json','w'))
for it in sector_items('f',5):
    gg=make_guard(spec)
    r=run_episode(cond_of(it),push=(it['J']/it['dur'],it['dur'],math.radians(it['ang'])),guard=gg,T_after=2.6)
    rig=r['rig']
    print(round(it['ang']),'floor',r['t_floor'],'self',r['t_self'],rig.mon.self_pairs,{n:round(v) for n,v in rig.contact_log.items() if 'hand' in n or 'wrist' in n},'min_clear',r['min_clear'],'end',r['end_pose'],r['t_fire'])
