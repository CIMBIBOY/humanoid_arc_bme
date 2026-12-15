"""python night/hands/build_h.py X.json OUT.npz [BASE.npz]  : applies a cma_h parameter file (arm + waist knots) on top of BASE (default getup_back_v2) and saves/validates."""
import sys, json; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import numpy as np, cma_h as C, planedit as PE, player_core as PC
if __name__=='__main__':
    base=sys.argv[3] if len(sys.argv)>3 else 'traj/getup_back_v2.npz'
    B=PC.load_traj(base); x=np.array(json.load(open(sys.argv[1]))['x'])
    tr=C.tr_of(B,x,use_comp=False)
    q=np.asarray(tr['q_ref']); lo=PC.JOINT_RANGE[:,0]; hi=PC.JOINT_RANGE[:,1]; tr['q_ref']=np.clip(q,lo+1e-4,hi-1e-4)
    PE.save(tr,sys.argv[2]); z=PC.load_traj(sys.argv[2]); print('validate',PC.validate(z,need_envelope=True))
