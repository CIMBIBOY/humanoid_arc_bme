import sys; sys.path.insert(0,'.')
from roll_t import *
from fall_guard import _arm
def stages(wy1=1.5,t1=1.2,t2=1.5,hip=0.0,knee=0.2,sp=-1.5,sr=0.3,el=1.4):
    leg=np.array([hip,0,0,knee,0.0,0]); a=_arm(sp,sr,0.0,el)
    p1=build_pose(leg,leg.copy(),np.array([wy1,0,0]),a,mirror_arm(a))
    p2=p1.copy(); p2[12]=0.0
    return [[t1,p1.tolist()],[t2,p2.tolist()]]
def run(item,st,T=8.0):
    g=make_guard({'cfg':{'passive':True,'roll_stages':st,'roll_t_max':sum(s[0] for s in st)+1.0}})
    r=run_episode(cond_of(item),push=(item['J']/item['dur'],item['dur'],math.radians(item['ang'])),guard=g,T_after=T)
    return r,g
if __name__=='__main__':
    for wy in (1.5,-1.5):
        res=[]
        for k,i in sides[:8]:
            r,g=run(SETS[k][i],stages(wy)); res.append((r['end_pose'],g.pose,g.state))
        print('wy',wy,res)
