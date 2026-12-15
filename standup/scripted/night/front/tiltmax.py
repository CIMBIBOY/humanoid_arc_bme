import sys,json; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted')); sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from hf_front import *
from player_core import load_traj
from multiprocessing import Pool
tr=load_traj(str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/traj/getup_front_v1.npz'))
N1=350
def one(a):
    c,yaw=a; r=run_plan(tr,c,yaw,hold=0.5,log=True,extra_s=0.0); L=r['L']; k=np.array(L['row'])<N1
    return float(np.max(np.array(L['tilt'])[k])), float(np.max(np.abs(np.array(L['tau'])[k]/EFF))) , float(max(np.abs(np.array(L['q'])[k]-0).max(),0))
if __name__=='__main__':
    rs=Pool(6).map(one,conds(101,20)); print('roll rows: pelvis tilt max over 20 conds: %.0f deg (min of maxima %.0f); tau/EFF max %.2f'%(max(r[0] for r in rs),min(r[0] for r in rs),max(r[1] for r in rs)))
