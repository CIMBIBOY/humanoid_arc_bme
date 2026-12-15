import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted')); sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from hf_front import *
from player_core import load_traj
from multiprocessing import Pool
def one(a):
    c,yaw=a; tr=load_traj(str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/traj/getup_candA9.npz'))
    r=H.run(tr,c,yaw,hold=2.0); return (bool(r['ok']),r['abort'],r['t_floor'],r['t_self'],r['z_end'])
if __name__=='__main__':
    cs=conds(101,20); rs=Pool(6).map(one,cs)
    print('candA9 from reset_lying, same 20 conds (cal, self-collision on): stood',sum(r[0] for r in rs),'/20  t_self>0:',sum(1 for r in rs if r[3]>0),' t_floor>0:',sum(1 for r in rs if r[2]>0),' aborts',sum(1 for r in rs if r[1]))
