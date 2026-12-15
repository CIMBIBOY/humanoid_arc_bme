import sys, json; sys.path.insert(0,'.'); sys.path.insert(0,'../..')
from fg_eval import *
import os
BODY=int(os.environ.get('FG_BODY','0'))
J0=json.load(open('jcrit.json' if BODY==0 else 'jcrit_pelvis.json')); angs=np.array(sorted(map(int,J0))); Jv=np.array([J0[str(a)] for a in angs])
def jc(a): return float(np.interp(a%360,np.r_[angs,360],np.r_[Jv,Jv[0]]))
def baseline_falls(it):
    c=cond_of(it); r=run_episode(c,push=(it['J']/it['dur'],it['dur'],math.radians(it['ang'])),body=it.get('body',0),T_after=3.0); return r['fell']
def gen(i):
    rng=np.random.default_rng(5000+i)
    ang=float(rng.uniform(0,360)); d=float(rng.uniform(0.08,0.2)); J=jc(ang)*float(rng.uniform(1.3,2.2))
    a={}
    if rng.uniform()<0.5:
        a={'dy':float(rng.choice([-0.015,0.015])),'friction':float(rng.choice([0.6,0.6,1.0]))}
        a['kpL' if rng.uniform()<0.5 else 'kpR']=0.9
    it=dict(body=BODY,i=i%100,cseed=202,ang=ang,J=J,dur=d,asym=a)
    for _ in range(8):
        if baseline_falls(it): break
        it['J']*=1.15
    return it
if __name__=='__main__':
    with Pool(5) as p: items=p.map(gen,range(300))
    json.dump(items,open('train.json' if BODY==0 else 'train_pelvis.json','w'),indent=1); print(len(items))
