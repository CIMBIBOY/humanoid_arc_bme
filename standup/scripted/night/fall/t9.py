import sys; sys.path.insert(0,'.')
from fg_eval import *
class Rec(FallGuard):
    pass
from fall_guard import FallGuard
def one2(item):
    g=FallGuard(cfg={'xi_margin':9.0,'tilt_hard':999,'tilt_soft':999},com_b=tr['com_b'][-1]); 
    sds=[]; tl=[]; rt=[]
    orig=g.step
    def st(t,q,dq,quat,gyro,tau=None,q_cmd=None):
        o=orig(t,q,dq,quat,gyro,tau,q_cmd); 
        if 'sd' in g.feat: sds.append(g.feat['sd']); tl.append(g.feat['tilt']); rt.append(g.feat['rate'])
        return o
    g.step=st
    r=run_episode(cond_of(item),push=(item['J']/item['dur'],item['dur'],math.radians(item['ang'])),guard=g,T_after=2.5)
    return max(sds),max(tl),max(rt),item['ang']
if __name__=='__main__':
    for k in ('D2',):
        R=[one2(it) for it in SETS[k]]
        A=np.array(R); print(k,'max sd: max',A[:,0].max().round(3),'mean',A[:,0].mean().round(3),'| tilt max',A[:,1].max().round(1),'| rate max',A[:,2].max().round(2))
        print(np.round(np.sort(A[:,0])[-6:],3))
