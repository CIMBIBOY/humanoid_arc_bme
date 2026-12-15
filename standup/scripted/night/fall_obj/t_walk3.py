import os,sys
sys.path.insert(0,'.')
import objlib as O, numpy as np
import mix_h as MH
MH.ARGS.floor='fric'
O.WALK[0]=1; O.MIX[0]=[(sys.argv[1],1.0)]; O.OBJ[0]=int(sys.argv[2]); O.WALK_STEPS=(int(sys.argv[3]),int(sys.argv[3])+1)
import mix_h3 as M3
if len(sys.argv)>4: O.WALK_PAUSE=float(sys.argv[4])
if len(sys.argv)>5: O.WALK_STRIDE=(float(sys.argv[5]),float(sys.argv[5])+0.02)
from multiprocessing import Pool
def f(i):
    it=O.build_item_obj(711,i,40)
    if it is None: return None
    ev=M3.run_event3(it,None); return ev["fell"], ev["hands"].get("t_tilt15"), i
if __name__=='__main__':
    with Pool(8) as p: r=p.map(f,range(16))
    r=[x for x in r if x is not None]; print(sys.argv[1:], 'fell', sum(x[0] for x in r),'/',len(r), [(x[2],x[1]) for x in r if x[0]])
