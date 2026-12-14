import os,sys,time
sys.path.insert(0,'.')
import objlib as O, numpy as np, mujoco
O.WALK[0]=1; O.MIX[0]=[(sys.argv[2],1.0)]
import mix_h3 as M3, mix_h as MH
MH.ARGS.floor='fric'
for p in sys.argv[3:]:
    if p=='arc': O.WALK_ARC[0]=1; continue
    if p=='noobj': O.OBJ[0]=0; continue
    k,v=p.split('=')
    if k=='steps': O.WALK_STEPS=(int(v),int(v)+1); continue
    O.WALK_PARAMS[k]=float(v)
seed=int(sys.argv[1]); n=int(sys.argv[4]) if False else 6
import json
res=[]
for i in range(8):
    t=time.time(); it=O.build_item_obj(seed,i,n+8)
    if it is None: print(i,'no item'); continue
    ep,kind,snap,plan=it
    ev=M3.run_event3(it,None)
    print(i,kind,ev['fell'],ev.get('n_steps'),ev.get('walk_v'),ev['hands'],round(time.time()-t,1),flush=True)
