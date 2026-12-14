import sys; sys.path.insert(0,'.')
from fg_eval import *
J0=json.load(open('jcrit.json')); angs=np.array(sorted(map(int,J0))); Jv=np.array([J0[str(a)] for a in angs])
def jc(a): return float(np.interp(a%360,np.r_[angs,360],np.r_[Jv,Jv[0]]))
rng=np.random.default_rng(55)
out=[]
for i in range(30):
    ang=float(rng.uniform(0,360)); d=float(rng.uniform(0.08,0.2)); frac=float(rng.uniform(0.75,1.0))
    it=dict(i=i,ang=ang,J=jc(ang)*frac,dur=d,asym={},frac=frac)
    r0=run_episode(cond_of(it),push=(it['J']/d,d,math.radians(ang)),T_after=3.0)
    g=make_guard({'cfg':{}})
    r1=run_episode(cond_of(it),push=(it['J']/d,d,math.radians(ang)),guard=g,T_after=3.0)
    out.append((round(frac,2),r0['fell'],r1['t_fire']))
print('recovered by baseline:',sum(not o[1] for o in out),'of',len(out))
print('guard fired on recovered:',sum((not o[1]) and o[2] is not None for o in out),' fired on falls:',sum(o[1] and o[2] is not None for o in out),'of',sum(o[1] for o in out))
print([o for o in out if (not o[1]) and o[2] is not None])
