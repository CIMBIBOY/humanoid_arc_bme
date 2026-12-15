import sys, json; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import numpy as np, arm, cma_h as C, planedit as PE
from player_core import load_traj
def mkx0(pit,roll,el,wr,waist,base='traj/getup_back_v2.npz',win=(2.0,2.3,3.0,3.6),wwin=(2.4,2.8,3.6,4.0)):
    B=load_traj(base); q=np.asarray(B['q_ref']); t=PE.tvec(B); X=np.zeros((C.NK,C.NJ))
    for ik,tk in enumerate(C.KN[1:-1]):
        i=int(round(tk/0.02)); w=float(arm.win(np.array([tk]),*win)[0]); ww=float(arm.win(np.array([tk]),*wwin)[0])
        for k,(val,j) in enumerate(((pit,15),(roll,16),(el,18),(wr,20))):
            if val is not None: X[ik,k]=w*(val-q[i,j])
        X[ik,4]=ww*waist
    return X.reshape(-1)
if __name__=='__main__':
    x=mkx0(float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]) if sys.argv[4]!='none' else None,None,float(sys.argv[5]))
    x=np.clip(x,C.LO,C.HI); json.dump(dict(J=0,x=x.tolist()),open(sys.argv[1],'w')); print(np.round(x.reshape(C.NK,C.NJ),2))
