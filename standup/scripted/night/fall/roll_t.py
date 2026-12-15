import sys; sys.path.insert(0,'.'); sys.path.insert(0,'../..')
from fg_eval import *
from fall_guard import build_pose,_arm,mirror_arm
base=json.load(open('base.json'))
sides=[(k,i) for k in ('D0','D1') for i,r in enumerate(base[k]) if r['end_pose'].startswith('side')]
print(sides)
def roll_pose(hip=0.5,knee=0.3,ank=0.0,wp=-0.2,sp=-1.5,sr=0.3,sy=0.0,el=1.4):
    leg=np.array([hip,0,0,knee,ank,0]); a=_arm(sp,sr,sy,el); return build_pose(leg,leg.copy(),np.array([0,0,wp]),a,mirror_arm(a))
def run_roll(item,rp,verbose=True):
    spec={'cfg':{'passive':True,'roll_pose':rp.tolist()}}
    g=make_guard(spec)
    r=run_episode(cond_of(item),push=(item['J']/item['dur'],item['dur'],math.radians(item['ang'])),guard=g,T_after=7.0)
    return r,g
if __name__=='__main__':
    for k,i in sides:
        it=SETS[k][i]; r,g=run_roll(it,roll_pose())
        print(k,i,'end',r['end_pose'],'state',g.state,g.pose,'floor',r['t_floor'],'self',r['t_self'],'tilt',r['tilt_end'])
