import sys; sys.path.insert(0,'.')
from roll_t3 import *
RD=0.0
def run2(item,st,T=8.0):
    g=make_guard({'cfg':{'passive':True,'roll_stages':st,'roll_t_max':sum(s[0] for s in st)+1.0}})
    r=run_episode(cond_of(item),push=(item['J']/item['dur'],item['dur'],math.radians(item['ang'])),guard=g,T_after=T,reset_on='rolling',reset_delay=RD)
    return r,g
if __name__=='__main__':
    st=stages(float(sys.argv[1]) if len(sys.argv)>1 else 1.5)
    out=[]
    for k,i in sides:
        r,g=run2(SETS[k][i],st); out.append((k,i,g.pose,r['t_floor'],r['t_self'],r['hand_v']))
        print(out[-1],flush=True)
    print('supine',sum(o[2]=='supine' for o in out),'/',len(out),'hand ok',sum(o[3]==0 and o[4]==0 for o in out))
