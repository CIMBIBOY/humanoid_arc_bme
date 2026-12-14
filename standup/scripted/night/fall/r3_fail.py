import json,sys
d=json.load(open(sys.argv[1])); b=d['base']
for g,v in d['runs'].items():
    r=v['res']; s=v['summary']
    print(g,'whole-free',s['hand_free_guard'],'/',s['n_fall_base'],'post-fire',s['hand_free_post_guard'],'kinds',s['whole_free_by_kind'],'hinge',s['clear_h_total_mean'],'induced',s['induced'],'fa',s['false_alarm'],'poses',s['poses_guard'],'torso',s['torso_guard'],'arm',s['arm_guard'], 'pelvis', s['pelvis_guard'])
    if len(sys.argv)>2:
        for k in r:
            if b[k]['fell']:
                h=r[k]['hands']
                if h['t_floor']+h['t_self']>0:
                    e=r[k]; print('  ',k,b[k]['kind'][:8],b[k].get('ang_deg'),b[k].get('where'),'dir',None if e['gdir'] is None else round(e['gdir']),h,'post',e['hands_post'],'first',round(e['t_first_hand'],2),e['first_kind'],list(e['pairs'].items())[:2],e['pose'],'fire',e['t_fire_rel'])
