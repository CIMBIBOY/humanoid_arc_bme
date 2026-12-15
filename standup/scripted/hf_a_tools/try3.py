import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[3] / 'standup/scripted')); sys.path.insert(0,'.')
import numpy as np, json
import hf_build as B, hf_lib as H, hf_plan as HP
from hf_build import P
from traj import sym_pose
a=np.array(json.load(open('sits4_final.json'))['x'][:13])
path=json.load(open('path5.json'))
pose={d:np.array(x) for d,x,m in path}
def vars_to_q(x): return P(x[0],x[1],x[2],x[3],x[4],x[5],x[6])
def keys(seg=1.0,pause=0.5,tail_hold=1.2,shift=0.0):
    ks=B.sit_keys(a); G=ks[-1][2]; t=ks[-1][0]
    out=[(tt,q,g,"situp",False) for (tt,q,g) in ks]
    out.append((t+pause,ks[-1][1],G,"tuck",False)); t+=pause
    q_end=ks[-1][1]
    q32=vars_to_q(pose[-0.32])
    for f in (0.5,):
        t+=1.2; out.append((t,(1-f)*q_end+f*q32,G,"tuck",False))
    for D in (-0.32,-0.25,-0.2,-0.16,-0.12,-0.09):
        t+=seg; out.append((t,vars_to_q(pose[D]),G,"tuck",False))
    out.append((t+tail_hold,HP.Q_SQ.copy(),HP.KP_SQ.copy(),"tuck",True))
    return out
if __name__=="__main__":
    for seg in (1.0,2.0):
        tr=HP.plan(keys(seg)); N1=tr['N1']
        cond=H.cal_cond({"rand":{},"seed":0,"noise":0.0})
        r=H.run(tr,cond,0.0,log=True,t_stop=N1*0.02+1.0); L=r['L']
        print('seg',seg,'abort',r['abort'],'t_self',r['t_self'],'t_floor',r['t_floor'])
        for i in range(100,len(L['z']),15):
            q=L['q'][i]; print(f"{i*.02:4.1f} tilt={L['tilt'][i]:4.0f} z={L['z'][i]:.2f} com={np.round(L['com'][i][:2],2)} hip={q[0]:.2f} kn={q[3]:.2f} ank={q[4]:.2f} wst={q[14]:.2f} sh={q[15]:.2f}")
