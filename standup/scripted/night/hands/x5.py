import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
sys.argv=[sys.argv[0]]+sys.argv[1:]
import cma_h as C, numpy as np, time
from player_core import load_traj
from multiprocessing import Pool
if __name__=='__main__':
    BASE=load_traj('traj/getup_back_v2.npz'); pool=Pool(10); t0=time.time()
    REF=pool.map(C.one,[(BASE,None,j) for j in C.JOBS]); print('ref',time.time()-t0, C.score(REF,REF,np.zeros(1)))
    print({k:np.mean([r[k] for r in REF]) for k in ('hf','hs','tf')}, sum(r['sit'] for r in REF), len(REF))
