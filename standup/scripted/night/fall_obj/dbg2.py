import sys; sys.path.insert(0,'.')
import objlib as O, numpy as np, json
import mix_h as M, mix_h3 as M3
M.ARGS.floor='fric'; O.WALK[0]=1; O.MIX[0]=O.WALK_KINDS; O.WALK_STEPS=(2,4)
spec=json.load(open(sys.argv[2] if len(sys.argv)>2 else '../fall/final_spec_v3.json'))
it=O.build_item_obj(801,int(sys.argv[1]),240)
eb=M3.run_event3(it,None); print('base fell',eb['fell'],eb['kind'],{k:eb[k] for k in ('t_dist','mom_J','box_h','box_dist','step_k','n_steps') if k in eb}, eb['hands'].get('t_tilt15'))
eg=M3.run_event3(it,spec); g=it[0].reflex
print('guard fell',eg['fell'],'fire',eg['t_fire_rel'],'reason',g.reason,'dir',eg['gdir'],'feat',{k:(np.round(v,3) if hasattr(v,'shape') else round(v,3)) for k,v in g.feat.items()},'tilt15',eg['hands'].get('t_tilt15'),'recovered',g.recovered, 'state',g.state)
