import sys, json; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import cma_h4 as C, numpy as np
from player_core import load_traj
from multiprocessing import Pool
if __name__=='__main__':
    BASE=load_traj('traj/getup_back_v2.npz'); x=np.array(json.load(open(sys.argv[1]))['x']); pool=Pool(4)
    REF=pool.map(C.one,[(BASE,None,j) for j in C.JOBS]); R=pool.map(C.one,[(BASE,x,j) for j in C.JOBS])
    print('sit',sum(r['sit'] for r in R),'tf0',sum(r['tf']==0 for r in R),'tf mean',np.mean([r['tf'] for r in R]),'hf',np.mean([r['hf'] for r in R]),'hs',np.mean([r['hs'] for r in R]))
    print('per cond tf',[round(r['tf'],2) for r in R]); print('sit',[int(r['sit']) for r in R])
    print(np.round(x.reshape(C.NK,C.NJ),2))
